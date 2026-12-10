"""ShardPPA: one dense model on N GPUs, each GPU holding a w = d / N slice of every token's state.

Per layer and per share g, for a document of color c (colors rotate with the layer):
  attention sublayer: RMSNorm of the slice, attention on a = w / N channels (Wqkv_g[c]), then the Monarch mix:
                      A_g[c], all-to-all (piece h of every share's w values goes to share h), B_h[c]
  FFN sublayer:       RMSNorm, SwiGLU of color c on the slice, then the same mix
Each token uses one color's blocks: 1/N of each share's parameters and FLOPs (the PPA rule). The two-level vocabulary
head (p(block), then the word inside the block) needs the full state once per step: each token's slices go to the
GPU that owns its target word's block.

Two implementations of the same function, written so one checks the other:
  ShardPPAReference  all N shares in one process (the all-to-all is a transpose); defines correct behaviour
  ShardPPA           one share per process (torch.distributed); the production model
`ShardPPA.load_from_reference` and `reference_grads` let the tests compare them exactly in float64.

Origin: our research prototype `shard_model.py` (exactness tests, quality at 1x tokens and 8 x H100 speed are in receipts/).
"""
from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..config import ModelConfig
from ..parallel.collectives import group_active, sum_across, sum_values
from ..parallel.exchange import COMM_MODES, EXCHANGE_IMPLS, exchange
from .layers import apply_rope, doc_causal_attention, qk_rms, rms_norm, rope_tables

_BLOCK_KEYS = ("wqkv", "a1", "b1", "wg", "wu", "wd", "a2", "b2")
_PART_KEYS = {"attn": ("wqkv",), "mix": ("a1", "b1", "a2", "b2"), "ffn": ("wg", "wu", "wd")}
_AVS_KEYS = ("win", "wdt", "wB", "wC")
_AVS_SHARE_KEYS = ("conv", "dt_bias", "log_A", "D_skip")     # per share, not per color


def _layer_keys(avs: bool) -> tuple:
    """Color-block weights of one layer: AVS layers have win/wdt/wB/wC where attention layers have wqkv."""
    return (_AVS_KEYS if avs else ("wqkv",)) + _BLOCK_KEYS[1:]


def _vocab_logits(h: torch.Tensor, w: torch.Tensor, fp8: bool) -> torch.Tensor:
    if fp8:
        from .fp8 import fp8_matmul_t
        return fp8_matmul_t(h, w)
    return h @ w.t()


def _scan(a: torch.Tensor, b: torch.Tensor, dim: int):
    """Inclusive scan of h_i = a_i * h_(i-1) + b_i along dim (Hillis-Steele over the associative composition
    (a2, b2) o (a1, b1) = (a2 a1, a2 b1 + b2)); a in [0, 1], so it cannot overflow. From ANITE's AVS (avs_mixer.py)."""
    n = a.shape[dim]
    step = 1
    while step < n:
        k = n - step
        a_new = torch.cat([a.narrow(dim, 0, step), a.narrow(dim, step, k) * a.narrow(dim, 0, k)], dim)
        b_new = torch.cat([b.narrow(dim, 0, step),
                           torch.addcmul(b.narrow(dim, step, k), a.narrow(dim, step, k), b.narrow(dim, 0, k))], dim)
        a, b = a_new, b_new
        step *= 2
    return a, b


def _scan_chunked(dA: torch.Tensor, xs: torch.Tensor, chunk: int) -> torch.Tensor:
    """h_t = dA_t * h_(t-1) + xs_t along dim 1, chunkwise: scan inside chunks, then across chunk ends, then combine.
    T must be a multiple of `chunk`."""
    b, t, c = dA.shape
    n = t // chunk
    a_c, h_c = _scan(dA.view(b, n, chunk, c), xs.view(b, n, chunk, c), 2)
    if n > 1:
        ones = torch.ones_like(a_c[:, :1, -1:])
        start = torch.cat([torch.zeros_like(ones), h_c[:, :-1, -1:]], 1)
        decay = torch.cat([ones, a_c[:, :-1, -1:]], 1)
        _, carry = _scan(decay, start, 1)
        h_c = h_c + a_c * carry
    return h_c.reshape(b, t, c)


class _AVSScan(torch.autograd.Function):
    """The scan with its own backward. The gradient of a linear recurrence is the same recurrence run backwards in
    time: g_t = dL/dh_t + dA_(t+1) g_(t+1); then dL/dxs_t = g_t and dL/ddA_t = g_t h_(t-1). So backward keeps only
    dA and h (two tensors), instead of every intermediate of the forward scan, and runs one more scan."""

    @staticmethod
    def forward(ctx, dA, xs, chunk):
        with torch.no_grad():
            h = _scan_chunked(dA, xs, chunk)
        ctx.save_for_backward(dA, h)
        ctx.chunk = chunk
        return h

    @staticmethod
    def backward(ctx, gh):
        dA, h = ctx.saved_tensors
        nxt = torch.cat([dA[:, 1:], torch.zeros_like(dA[:, :1])], 1)            # dA_(t+1), 0 after the end
        g = _scan_chunked(nxt.flip(1), gh.flip(1), ctx.chunk).flip(1)
        prev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], 1)            # h_(t-1), 0 before the start
        return g * prev, g, None


class _AVSCore(torch.autograd.Function):
    """The AVS core as one operation with its own backward:
        dt = softplus(dtr + dt_bias);  dA = exp(-exp(log_A) dt);  h_t = dA_t h_(t-1) + dt_t B_t xc_t
        y = (C h + D xc) silu(z)
    Inputs are [B, T, C] in sequence order; dt_bias, log_A, D are [C]. Backward stores the five inputs and h, and
    recomputes the cheap elementwise parts, instead of keeping about 15 intermediates; the math is computed in at
    least float32 and returned in the inputs' dtype.
    h0 [B, C] is the state before the first token (zeros when the sequence starts fresh); the second output is the
    state after the last token, so a long sequence can run window by window with exactly the same result. Gradients
    flow through both (into h0, and from the final state), so windows can also be trained as one graph."""

    @staticmethod
    def forward(ctx, xc, dtr, bv, cv, z, dt_bias, log_A, D, h0, chunk):
        acc = torch.promote_types(xc.dtype, torch.float32)
        f = [t.to(acc) for t in (xc, dtr, bv, cv, z)]
        xc_, dtr_, bv_, cv_, z_ = f
        dt = F.softplus(dtr_ + dt_bias.to(acc))
        E = torch.exp(log_A.to(acc))
        dA = torch.exp(-E * dt)
        u = dt * bv_ * xc_
        h0_ = h0.to(acc)
        u = torch.cat([u[:, :1] + dA[:, :1] * h0_[:, None], u[:, 1:]], 1)   # h_1 = dA_1 h0 + u_1
        h = _scan_chunked(dA, u, chunk)
        y = (cv_ * h + D.to(acc) * xc_) * F.silu(z_)
        ctx.save_for_backward(xc, dtr, bv, cv, z, dt_bias, log_A, D, h0, h)
        ctx.chunk = chunk
        return y.to(xc.dtype), h[:, -1].to(h0.dtype)

    @staticmethod
    def backward(ctx, gy, gh_last):
        xc, dtr, bv, cv, z, dt_bias, log_A, D, h0, h = ctx.saved_tensors
        acc = h.dtype
        xc_, dtr_, bv_, cv_, z_, gy = (t.to(acc) for t in (xc, dtr, bv, cv, z, gy))
        r = dtr_ + dt_bias.to(acc)
        dt = F.softplus(r)
        E = torch.exp(log_A.to(acc))
        dA = torch.exp(-E * dt)
        sig = torch.sigmoid(z_)
        pre = cv_ * h + D.to(acc) * xc_
        gpre = gy * z_ * sig
        gz = gy * pre * sig * (1 + z_ * (1 - sig))
        gcv = gpre * h
        gD = (gpre * xc_).sum((0, 1))
        gxc = gpre * D.to(acc)
        nxt = torch.cat([dA[:, 1:], torch.zeros_like(dA[:, :1])], 1)
        gh = gpre * cv_
        if gh_last is not None:                                                  # gradient from the final state
            gh = torch.cat([gh[:, :-1], gh[:, -1:] + gh_last.to(acc)[:, None]], 1)
        g = _scan_chunked(nxt.flip(1), gh.flip(1), ctx.chunk).flip(1)             # dL/du, u = dt B xc
        prev = torch.cat([h0.to(acc)[:, None], h[:, :-1]], 1)                     # h_(t-1); h0 before the start
        gh0 = g[:, 0] * dA[:, 0]
        gdA = g * prev
        gxc = gxc + g * dt * bv_
        gbv = g * dt * xc_
        gdt = g * bv_ * xc_ - gdA * dA * E
        glogA = -(gdA * dA * E * dt).sum((0, 1))
        gr = gdt * torch.sigmoid(r)
        out = [t.to(x.dtype) for t, x in ((gxc, xc), (gr, dtr), (gbv, bv), (gcv, cv), (gz, z))]
        return (*out, gr.sum((0, 1)).to(dt_bias.dtype), glogA.to(log_A.dtype), gD.to(D.dtype),
                gh0.to(h0.dtype), None)


def avs_core(xc, dtr, bv, cv, z, dt_bias, log_A, D, chunk: int = 8, h0=None, return_state: bool = False):
    """y = (C h + D xc) silu(z) with h the AVS scan of dt B xc (see _AVSCore). [B, T, C] in sequence order.
    h0 [B, C]: state carried in from the previous window (None: start from zero). return_state: also return the
    state after the last token [B, C], to carry into the next window."""
    if xc.shape[1] % chunk:
        raise ValueError(f"AVS needs the sequence length to be a multiple of {chunk}")
    if h0 is None:
        h0 = xc.new_zeros(xc.shape[0], xc.shape[2], dtype=torch.promote_types(xc.dtype, torch.float32))
    y, h_last = _AVSCore.apply(xc, dtr, bv, cv, z, dt_bias, log_A, D, h0, chunk)
    return (y, h_last) if return_state else y


def avs_scan(dA: torch.Tensor, xs: torch.Tensor, chunk: int = 8) -> torch.Tensor:
    """h_t = dA_t * h_(t-1) + xs_t over time (dim 1) for every channel, h_0 = 0. dA, xs [B, T, C] -> h [B, T, C].
    Chunk 8 measured fastest on the RTX 5060 (bench_avs.py); the result does not depend on the chunk."""
    b, t, c = dA.shape
    if t % chunk:
        raise ValueError(f"AVS needs the sequence length to be a multiple of {chunk}")
    if torch.is_grad_enabled() and (dA.requires_grad or xs.requires_grad):
        return _AVSScan.apply(dA, xs, chunk)
    return _scan_chunked(dA, xs, chunk)


# ===================================================================================== reference (one process)
class _ReferenceLayer(nn.Module):
    """One layer for all N shares, state x [B, T, N, w]. Parameters are [colors, shares, in, out]."""

    def __init__(self, c: ModelConfig, layer: int, color_offset: int = 0, all_colors: tuple = (),
                 shared_colors: tuple = (), tied: bool = False, avs: bool = False):
        super().__init__()
        n, w, a, f = c.n_shares, c.width, c.attn_channels, c.ffn_per_color
        self.n, self.w, self.a, self.layer, self.off = n, w, a, layer, color_offset
        self.all_colors = tuple(all_colors)
        self.seq_color = None        # sequence colors: when set, every segment of the sequence uses this color
        self.causal = True           # False: every position sees the whole sequence (image and video diffusion)
        self.qk_norm = False         # True: RMS-normalise queries and keys per head (image models)
        # images: the token order this AVS layer scans in (a LongTensor of positions, for example the patches by
        # rows or by columns); it is scanned forwards and backwards and the two results averaged. None: one causal
        # scan in sequence order (text).
        self.scan_order = None
        # long sequences in windows (causal AVS only): when carry is True, each call starts from `state` (the last
        # 3 conv inputs and the scan state of the previous window; None: a fresh sequence) and leaves the new state
        # there. Window lengths must be multiples of doc_len * N so segment colors continue across windows.
        self.carry = False
        self.state = None
        self.hs, self.hd, self.eps = c.heads_per_share, c.head_dim, c.norm_eps

        def p(*shape, std=0.02):
            return nn.Parameter(torch.randn(*shape) * std)

        self.avs = avs
        if avs:
            # AVS (ANITE Void Scan) in place of attention: a selective scan on a = w / N channels per share. The
            # recurrence is per channel, so each share scans its own channels with no communication; the
            # projections use colors; the output goes through the same Monarch mix (a1, b1) as attention.
            self.win = p(n, n, w, 2 * a)                                   # -> [xp | z]
            self.wdt, self.wB, self.wC = p(n, n, a, a), p(n, n, a, a), p(n, n, a, a)
            self.conv = nn.Parameter(torch.randn(n, a, 4) * 0.5)          # causal depthwise conv, kernel 4
            self.dt_bias = nn.Parameter(torch.full((n, a), math.log(math.expm1(0.01))))
            self.log_A = nn.Parameter(torch.zeros(n, a))
            self.D_skip = nn.Parameter(torch.ones(n, a))
        else:
            self.wqkv = p(n, n, w, 3 * a)
        self.a1, self.b1 = p(n, n, a, w, std=a ** -0.5), p(n, n, w, w, std=w ** -0.5 * 0.5)
        self.wg, self.wu, self.wd = p(n, n, w, f), p(n, n, w, f), p(n, n, f, w)
        self.a2, self.b2 = p(n, n, w, w, std=w ** -0.5), p(n, n, w, w, std=w ** -0.5 * 0.5)
        self.n1 = nn.Parameter(torch.ones(n, w))
        self.n2 = nn.Parameter(torch.ones(n, w))
        # shared + per-color weights: color c of a shared part uses (s_<name> + <name>[c]) / 2. The shared term takes
        # its gradient from every token, so all colors write and read the residual stream (and attention's keys) in
        # one common space; the per-color terms start at zero and learn each color's own part. The 1/2 keeps the step
        # size of the effective weight what it was (AdamW moves each term about one learning-rate step, so a plain sum
        # would move twice as far). FLOPs per token and communication are unchanged (the sum is formed once per step,
        # on weights each GPU already holds).
        self.shared = tuple(shared_colors)
        for part in self.shared:
            for name in (_AVS_KEYS if part == "attn" and avs else _PART_KEYS[part]):
                own = getattr(self, name)
                setattr(self, "s_" + name, nn.Parameter(2 * own.data[0].clone()))
                own.data.zero_()
                if tied:                     # DIAGNOSTIC: no per-color term at all (fewer parameters than the model)
                    own.requires_grad_(False)

    def _wt(self, name: str, c: int) -> torch.Tensor:
        """Weight block `name` of color c: [shares, in, out]."""
        w = getattr(self, name)[c]
        return 0.5 * (w + getattr(self, "s_" + name)) if hasattr(self, "s_" + name) else w

    def _colors(self, part: str, c: int):
        """The color blocks a part uses: one color (the model), or all N averaged (a quality DIAGNOSTIC only: same
        parameters, N times that part's compute, so it breaks the PPA rule on purpose)."""
        return range(self.n) if part in self.all_colors else (c,)

    def _mix(self, y, a, b):
        n, w = self.n, self.w
        u = torch.einsum("...sw,swv->...sv", y, a)
        u = u.unflatten(-1, (n, w // n)).transpose(-3, -2).flatten(-2)       # piece h of share g -> share h
        return torch.einsum("...sw,swv->...sv", u, b)

    def forward(self, x, cos, sin, doc_len: int, window: int):
        """x [B, T, N, w]. Segment j (doc_len tokens) uses color (j mod N + layer + offset) mod N for its projections
        and mixes; attention runs in sequence order over `window` tokens (T: the whole sequence; doc_len: inside each
        segment only)."""
        bsz, t, n, w = x.shape
        nd = t // doc_len
        if t % doc_len or nd % n:
            raise ValueError("need a whole number of segments per color")
        per = nd // n
        xd = x.view(bsz, nd, doc_len, n, w)
        if self.avs:
            o = self._avs(xd, bsz, t, nd, doc_len).reshape(bsz, nd, doc_len, n, self.a)
            return self._ffn_part(x, xd, o, bsz, nd, per, doc_len)
        qkv = x.new_empty(bsz, nd, doc_len, n, 3 * self.a)
        for s in range(n):                                                     # segments s, s+N, ... share color c
            c = ((s if self.seq_color is None else self.seq_color) + self.layer + self.off) % n
            h = rms_norm(xd[:, s::n], self.n1, self.eps)
            cs = self._colors("attn", c)
            qkv[:, s::n] = sum(torch.einsum("bpdsw,swk->bpdsk", h, self._wt("wqkv", cc)) for cc in cs) / len(cs)
        q, k, v = (z.reshape(bsz, t, n * self.hs, self.hd) for z in qkv.view(bsz, t, n, 3, self.hs, self.hd).unbind(3))
        if self.qk_norm:
            q, k = qk_rms(q), qk_rms(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.causal:
            o = doc_causal_attention(q, k, v, window)
        else:
            if self.avs:
                raise ValueError("AVS is causal; use attention layers for bidirectional models")
            o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        o = o.reshape(bsz, nd, doc_len, n, self.a)
        return self._ffn_part(x, xd, o, bsz, nd, per, doc_len)

    def _color(self, s: int) -> int:
        return ((s if self.seq_color is None else self.seq_color) + self.layer + self.off) % self.n

    def _avs(self, xd, bsz, t, nd, doc_len):
        """AVS over the whole sequence: projections per color group, then conv and scan per share channel."""
        n, a = self.n, self.a
        xz = xd.new_empty(bsz, nd, doc_len, n, 2 * a)
        for s in range(n):
            h = rms_norm(xd[:, s::n], self.n1, self.eps)
            xz[:, s::n] = torch.einsum("bpdsw,swk->bpdsk", h, self._wt("win", self._color(s)))
        xz = xz.view(bsz, t, n, 2 * a)
        xp, z = xz[..., :a], xz[..., a:]
        if self.scan_order is not None:
            order = self.scan_order.to(xd.device)
            ys = [self._avs_dir(xp, z, idx, bsz, t, nd, doc_len) for idx in (order, order.flip(0))]
            return (0.5 * (ys[0] + ys[1])).reshape(bsz, t, n, a)
        xflat = xp.reshape(bsz, t, n * a)
        if self.carry:
            tail = xflat.new_zeros(bsz, 3, n * a) if self.state is None else self.state[0].to(xflat.dtype)
            xin = torch.cat([tail, xflat], 1)
            conv = F.conv1d(xin.transpose(1, 2), self.conv.view(n * a, 1, 4), groups=n * a)
        else:
            conv = F.conv1d(xflat.transpose(1, 2), self.conv.view(n * a, 1, 4), padding=3, groups=n * a)[..., :t]
        xc = F.silu(conv.transpose(1, 2)).reshape(bsz, nd, doc_len, n, a)
        proj = xc.new_empty(bsz, nd, doc_len, n, 3 * a)                # dt | B | C in one matmul per color
        for s in range(n):
            col = self._color(s)
            w3 = torch.cat([self._wt("wdt", col), self._wt("wB", col), self._wt("wC", col)], -1)
            proj[:, s::n] = torch.einsum("bpdsk,skj->bpdsj", xc[:, s::n], w3)
        flat = (lambda u: u.reshape(bsz, t, n * a))
        dtr, bv, cv = (flat(u) for u in proj.split(a, -1))
        if self.carry:
            y, h_last = avs_core(flat(xc), dtr, bv, cv, z.reshape(bsz, t, n * a), self.dt_bias.reshape(-1),
                                 self.log_A.reshape(-1), self.D_skip.reshape(-1),
                                 h0=None if self.state is None else self.state[1], return_state=True)
            self.state = (xin[:, -3:], h_last)
            return y.reshape(bsz, t, n, a)
        y = avs_core(flat(xc), dtr, bv, cv, z.reshape(bsz, t, n * a), self.dt_bias.reshape(-1),
                     self.log_A.reshape(-1), self.D_skip.reshape(-1))
        return y.reshape(bsz, t, n, a)

    def _avs_dir(self, xp, z, idx, bsz, t, nd, doc_len):
        """One scan direction for images: the conv and the scan run with the tokens in order `idx`; the color
        projections run on each token's own segment color (original order). Returns y [B, T, N * a] in the
        original order. Only permutations are added, so it stays exact and per share."""
        n, a = self.n, self.a
        inv = torch.argsort(idx)
        xs = xp.reshape(bsz, t, n * a)[:, idx]
        conv = F.conv1d(xs.transpose(1, 2), self.conv.view(n * a, 1, 4), padding=3, groups=n * a)[..., :t]
        xc_s = F.silu(conv.transpose(1, 2))
        xc = xc_s[:, inv].reshape(bsz, nd, doc_len, n, a)                  # back to the original order
        proj = xc.new_empty(bsz, nd, doc_len, n, 3 * a)
        for s in range(n):
            col = self._color(s)
            w3 = torch.cat([self._wt("wdt", col), self._wt("wB", col), self._wt("wC", col)], -1)
            proj[:, s::n] = torch.einsum("bpdsk,skj->bpdsj", xc[:, s::n], w3)
        dtr, bv, cv = (u.reshape(bsz, t, n * a)[:, idx] for u in proj.split(a, -1))
        y = avs_core(xc_s, dtr, bv, cv, z.reshape(bsz, t, n * a)[:, idx], self.dt_bias.reshape(-1),
                     self.log_A.reshape(-1), self.D_skip.reshape(-1))
        return y[:, inv]

    def _ffn_part(self, x, xd, o, bsz, nd, per, doc_len):
        n, w = self.n, self.w
        out = torch.empty_like(x)
        for s in range(n):
            c = self._color(s)
            xs = xd[:, s::n].reshape(bsz, per * doc_len, n, w)
            os_ = o[:, s::n].reshape(bsz, per * doc_len, n, self.a)
            cm = self._colors("mix", c)
            xs = xs + sum(self._mix(os_, self._wt("a1", cc), self._wt("b1", cc)) for cc in cm) / len(cm)
            h = rms_norm(xs, self.n2, self.eps)
            cf = self._colors("ffn", c)
            y = sum(torch.einsum("btsf,sfw->btsw",
                                 F.silu(torch.einsum("btsw,swf->btsf", h, self._wt("wg", cc)))
                                 * torch.einsum("btsw,swf->btsf", h, self._wt("wu", cc)), self._wt("wd", cc)) for cc in cf) / len(cf)
            xs = xs + sum(self._mix(y, self._wt("a2", cc), self._wt("b2", cc)) for cc in cm) / len(cm)
            out.view(bsz, nd, doc_len, n, w)[:, s::n] = xs.view(bsz, per, doc_len, n, w)
        return out


class ShardPPAReference(nn.Module):
    """All N shares in one process. forward(ids, targets) -> mean loss (nats per token)."""

    def set_sequence_color(self, k: int | None) -> None:
        """Sequence colors (design candidate): every token of the sequence uses color (k + layer) mod N, so all of a
        document's tokens pass through the same function at each layer (queries and keys in one space). None: the
        default, color by 64-token segment. Each token still uses one color's blocks: FLOPs per token unchanged."""
        for layer in self.layers:
            layer.seq_color = k

    def __init__(self, c: ModelConfig, vocab_perm: torch.Tensor | None = None, color_offset: int = 0,
                 all_colors: tuple = (), shared_colors: tuple | None = None, tied: bool = False,
                 avs_layers: tuple | None = None):
        """avs_layers: layer indices that use AVS (ANITE Void Scan) instead of attention; the others keep full
        attention (the anchor).
        tied (DIAGNOSTIC, with shared_colors): freeze the per-color terms at zero, so those parts are color-free.
        shared_colors: parts whose color weights are a shared term plus a per-color term (see _ReferenceLayer).
        all_colors: parts ("attn", "ffn", "mix") that use every color's blocks averaged instead of one color: a
        quality DIAGNOSTIC that shows how much each part's 1/N selection costs (it breaks the PPA rule on purpose)."""
        super().__init__()
        c.validate()
        if shared_colors is None:
            shared_colors = ("attn", "mix", "ffn") if c.shared_colors else ()
        if avs_layers is None:
            avs_layers = c.avs_layers
        self.c, self.n, self.w, self.vb = c, c.n_shares, c.width, c.vocab_block
        self.embed = nn.Parameter(torch.randn(c.vocab_size, c.dim) * 0.02)
        self.layers = nn.ModuleList(_ReferenceLayer(c, i, color_offset, all_colors, shared_colors, tied,
                                                    avs=i in avs_layers) for i in range(c.n_layers))
        self.norm_f = nn.Parameter(torch.ones(c.dim))
        self.lm_head = nn.Parameter(torch.randn(c.vocab_size, c.dim) * 0.02)
        self.block_head = nn.Parameter(torch.randn(c.n_shares, c.dim) * 0.02)
        self.register_buffer("vocab_perm", None if vocab_perm is None else vocab_perm.clone())

    def forward(self, ids, targets):
        b, t = ids.shape
        c, n = self.c, self.n
        x = F.embedding(ids, self.embed).view(b, t, n, self.w)
        cos, sin = rope_tables(t, c.head_dim, c.rope_base, ids.device, x.dtype)
        window = t if c.attention == "full" else c.doc_len
        for layer in self.layers:
            x = layer(x, cos, sin, c.doc_len, window)
        h = rms_norm(x.reshape(b * t, c.dim), self.norm_f, c.norm_eps)
        tgt = targets.reshape(-1)
        if self.vocab_perm is not None:
            tgt = self.vocab_perm[tgt]
        tb, acc = tgt // self.vb, torch.promote_types(h.dtype, torch.float32)
        loss = F.cross_entropy((h @ self.block_head.t()).to(acc), tb, reduction="sum")
        for j in range(n):
            idx = (tb == j).nonzero().squeeze(1)
            wj = self.lm_head[j * self.vb:(j + 1) * self.vb]
            loss = loss + F.cross_entropy((h.index_select(0, idx) @ wj.t()).to(acc),
                                          tgt.index_select(0, idx) - j * self.vb, reduction="sum")
        return loss / tgt.numel()


# ===================================================================================== one share per process
class _ShareLayer(nn.Module):
    """One layer on ONE share: this rank's slice and this rank's blocks for every color."""

    def __init__(self, c: ModelConfig, layer: int, color_offset: int = 0, comm: str = "real",
                 impl: str = "functional", chunks: int = 1, avs: bool = False, shared: bool = False):
        super().__init__()
        n, w, a, f = c.n_shares, c.width, c.attn_channels, c.ffn_per_color
        self.n, self.w, self.a, self.layer, self.off, self.comm = n, w, a, layer, color_offset, comm
        self.impl, self.chunks = impl, chunks
        self.hs, self.hd, self.eps = c.heads_per_share, c.head_dim, c.norm_eps
        self.full = c.attention == "full"
        self.causal = True           # False: every position sees the whole sequence (image and video diffusion)
        self.qk_norm = False         # True: RMS-normalise queries and keys per head (image models)
        self.scan_order = None       # images: as _ReferenceLayer.scan_order (both directions, averaged)

        def z(*s):
            return nn.Parameter(torch.zeros(*s))      # filled by init_weights() or load_from_reference()

        self.avs = avs
        if avs:                                       # AVS sublayer (see _ReferenceLayer): this share's a channels
            self.win, self.wdt, self.wB, self.wC = z(n, w, 2 * a), z(n, a, a), z(n, a, a), z(n, a, a)
            self.conv, self.dt_bias, self.log_A, self.D_skip = z(a, 4), z(a), z(a), z(a)
        else:
            self.wqkv = z(n, w, 3 * a)
        self.a1, self.b1 = z(n, a, w), z(n, w, w)
        self.wg, self.wu, self.wd = z(n, w, f), z(n, w, f), z(n, f, w)
        self.a2, self.b2 = z(n, w, w), z(n, w, w)
        self.n1, self.n2 = nn.Parameter(torch.ones(w)), nn.Parameter(torch.ones(w))
        self.shared = shared
        if shared:                                    # shared + own: s_<name> is this share's shared block
            for k in _layer_keys(avs):
                setattr(self, "s_" + k, z(*getattr(self, k).shape[1:]))

    def _blk(self, name: str, idx: torch.Tensor) -> torch.Tensor:
        """The color blocks of weight `name` for the N color groups: own[c], or (own[c] + shared) / 2."""
        w = getattr(self, name).index_select(0, idx)
        return 0.5 * (w + getattr(self, "s_" + name)) if self.shared else w

    def init_weights(self):
        a, w = self.a, self.w
        with torch.no_grad():
            first = (("win", 0.02), ("wdt", 0.02), ("wB", 0.02), ("wC", 0.02)) if self.avs else (("wqkv", 0.02),)
            for name, std in first + (("a1", a ** -0.5), ("b1", w ** -0.5 * 0.5), ("wg", 0.02),
                                      ("wu", 0.02), ("wd", 0.02), ("a2", w ** -0.5), ("b2", w ** -0.5 * 0.5)):
                if self.shared:                       # as the reference: shared drawn at 2x, own starts at zero
                    getattr(self, "s_" + name).normal_(0, 2 * std)
                    getattr(self, name).zero_()
                else:
                    getattr(self, name).normal_(0, std)
            if self.avs:
                self.conv.normal_(0, 0.5)
                self.dt_bias.fill_(math.log(math.expm1(0.01)))
                self.log_A.zero_()
                self.D_skip.fill_(1.0)

    def _a2a(self, u):
        """[M, w] -> piece h of this rank's w values goes to rank h; returns [M, w], pieces in source order."""
        m, n = u.shape[0], self.n
        send = u.view(m, n, self.w // n).transpose(0, 1).contiguous().view(n * m, self.w // n)
        recv = exchange(send, n, self.comm, self.impl)
        return recv.view(n, m, self.w // n).transpose(0, 1).reshape(m, self.w)

    def _mix(self, inp, a_w, b_w):
        """Monarch mix of each group's rows: inp [n, m, k] @ A -> all-to-all -> @ B, giving [n, m, w].
        With chunks > 1 the rows are split: chunk i's exchange can run while chunk i+1's matmul computes
        (same result: every row is mixed independently)."""
        n, w = self.n, self.w
        if self.chunks == 1:
            m = inp.shape[1]
            return torch.bmm(self._a2a(torch.bmm(inp, a_w).reshape(n * m, w)).view(n, m, w), b_w)
        us = [torch.bmm(part, a_w) for part in inp.chunk(self.chunks, dim=1)]
        rs = [self._a2a(u.reshape(-1, w)) for u in us]
        return torch.cat([torch.bmm(r.view(n, -1, w), b_w) for r in rs], dim=1)

    def forward(self, xs, c6, s6, bsz: int, per: int, doc_len: int):
        """xs [groups, rows, w] in color-group layout (group s = documents s, s+N, ...; its color in this layer is
        (s + layer + offset) mod N). The N groups run as one batched job per sublayer; each mix is one all-to-all."""
        idx = (torch.arange(self.n, device=xs.device) + self.layer + self.off) % self.n
        if self.avs:
            xs = self.avs_sublayer(xs, idx, bsz, per, doc_len)
        else:
            xs = self.attn_sublayer(xs, idx, c6, s6, bsz, per, doc_len)
        return self.ffn_sublayer(xs, idx)

    def avs_sublayer(self, xs, idx, bsz: int, per: int, doc_len: int):
        """AVS on this share's a channels. Projections run in color-group layout (one batched matmul per color
        group); the conv and the scan run in sequence order on this share's channels only, so they need no
        communication; the output takes the same Monarch mix (one all-to-all) as attention."""
        n, m, a = self.n, xs.shape[1], self.a
        t = per * n * doc_len

        def seq(z):                                   # [n, rows, k] -> [B, T, k] (sequence order)
            return z.view(n, bsz, per, doc_len, -1).permute(1, 2, 0, 3, 4).reshape(bsz, t, -1)

        def groups(z):                                # [B, T, k] -> [n, rows, k] (color-group layout)
            return z.view(bsz, per, n, doc_len, -1).permute(2, 0, 1, 3, 4).reshape(n, m, -1)

        h = rms_norm(xs, self.n1, self.eps)
        xz = torch.bmm(h, self._blk("win", idx))
        xp, gate = xz[..., :a], xz[..., a:]
        if self.scan_order is not None:
            order = self.scan_order.to(xs.device)
            w3 = torch.cat([self._blk("wdt", idx), self._blk("wB", idx), self._blk("wC", idx)], -1)
            ys = []
            for o in (order, order.flip(0)):
                inv = torch.argsort(o)
                c_ = F.conv1d(seq(xp)[:, o].transpose(1, 2), self.conv.view(a, 1, 4), padding=3, groups=a)[..., :t]
                xc_o = F.silu(c_.transpose(1, 2))                             # this direction's order
                proj = seq(torch.bmm(groups(xc_o[:, inv]), w3))[:, o]        # colors on the original order
                dtr, bv, cv = proj.split(a, -1)
                y = avs_core(xc_o, dtr, bv, cv, seq(gate)[:, o], self.dt_bias, self.log_A, self.D_skip)
                ys.append(y[:, inv])
            y = groups(0.5 * (ys[0] + ys[1]))
            return xs + self._mix(y, self._blk("a1", idx), self._blk("b1", idx))
        conv = F.conv1d(seq(xp).transpose(1, 2), self.conv.view(a, 1, 4), padding=3, groups=a)[..., :t]
        xc_seq = F.silu(conv.transpose(1, 2))
        w3 = torch.cat([self._blk("wdt", idx), self._blk("wB", idx), self._blk("wC", idx)], -1)
        dtr, bv, cv = seq(torch.bmm(groups(xc_seq), w3)).split(a, -1)          # dt | B | C in one matmul
        y = groups(avs_core(xc_seq, dtr, bv, cv, seq(gate), self.dt_bias, self.log_A, self.D_skip))
        return xs + self._mix(y, self._blk("a1", idx), self._blk("b1", idx))

    def attn_sublayer(self, xs, idx, c6, s6, bsz: int, per: int, doc_len: int):
        n, m = self.n, xs.shape[1]

        def rope(z):                                                           # z [n, B, per, L, hs, hd]
            h = z.shape[-1] // 2
            z1, z2 = z[..., :h], z[..., h:]
            return torch.cat((z1 * c6 - z2 * s6, z1 * s6 + z2 * c6), dim=-1)

        h = rms_norm(xs, self.n1, self.eps)
        qkv = torch.bmm(h, self._blk("wqkv", idx)).view(n, bsz, per, doc_len, 3, self.hs, self.hd)
        q, k, v = qkv.unbind(4)
        if self.qk_norm:                                                       # each share normalises its own heads
            q, k = qk_rms(q), qk_rms(k)
        q, k = rope(q), rope(k)

        if self.full:
            # attention in sequence order over the whole sequence: q, k, v leave the color-group layout (they are
            # a = w / N channels wide, so this costs 1/N of moving the state) and the output comes back into it
            def seq(z):                                                        # [n, B, per, L, hs, hd] -> [B, T, hs, hd]
                return z.permute(1, 2, 0, 3, 4, 5).reshape(bsz, per * n * doc_len, self.hs, self.hd)

            if self.causal:
                o = doc_causal_attention(seq(q), seq(k), seq(v), per * n * doc_len)
            else:
                o = F.scaled_dot_product_attention(seq(q).transpose(1, 2), seq(k).transpose(1, 2),
                                                   seq(v).transpose(1, 2)).transpose(1, 2).contiguous()
            o = o.view(bsz, per, n, doc_len, self.a).permute(2, 0, 1, 3, 4).reshape(n, m, self.a)
        else:
            def heads(z):
                return z.reshape(n * bsz * per, doc_len, self.hs, self.hd)

            o = doc_causal_attention(heads(q), heads(k), heads(v), doc_len).reshape(n, m, self.a)
        return xs + self._mix(o, self._blk("a1", idx), self._blk("b1", idx))

    def ffn_sublayer(self, xs, idx):
        h = rms_norm(xs, self.n2, self.eps)
        y = torch.bmm(F.silu(torch.bmm(h, self._blk("wg", idx))) * torch.bmm(h, self._blk("wu", idx)),
                      self._blk("wd", idx))
        return xs + self._mix(y, self._blk("a2", idx), self._blk("b2", idx))


class ShardPPA(nn.Module):
    """One share per process (rank = share index, world = N). Every rank gets the SAME ids and targets.

    Collectives per step: 2 all-to-alls per layer (w wide), one number per token all-reduced for the final RMSNorm,
    N numbers per token for p(block), one all-to-all sending each token's slices to the owner of its target's
    vocabulary block, and the loss summed over ranks.
    vocab_cap: rows each vocabulary block receives per step (static shape, no host sync). None takes every row and is
    always exact; a cap below the largest block load drops rows (counted in `self.dropped`).
    fp8_head: the vocabulary matmul in FP8 (model/fp8.py).
    recompute: keep only each layer's input and recompute its inside during backward (activation checkpointing):
        memory per layer falls to one w-wide tensor per token, for about one extra forward pass of compute.
    head_chunk_rows: compute the vocabulary loss in chunks of this many rows, each recomputed in backward, so the
        [rows x words-per-block] logits never exist all at once (0 = one piece).
    Both are exact: the same numbers in a different order of work.
    """

    def __init__(self, c: ModelConfig, rank: int, vocab_perm: torch.Tensor | None = None, color_offset: int = 0,
                 vocab_cap: int | None = None, comm: str = "real", fp8_head: bool = False,
                 exchange_impl: str = "functional", overlap_chunks: int = 1, recompute: bool = False,
                 head_chunk_rows: int = 0, avs_layers: tuple | None = None, shared_colors: bool | None = None):
        super().__init__()
        self.recompute, self.head_chunk_rows = recompute, head_chunk_rows
        c.validate()
        if comm not in COMM_MODES or exchange_impl not in EXCHANGE_IMPLS or overlap_chunks < 1:
            raise ValueError(f"comm in {COMM_MODES}, exchange_impl in {EXCHANGE_IMPLS}, overlap_chunks >= 1")
        self.exchange_impl = exchange_impl
        self.c, self.rank, self.n, self.w, self.vb = c, rank, c.n_shares, c.width, c.vocab_block
        self.vocab_cap, self.comm, self.fp8_head, self.dropped = vocab_cap, comm, fp8_head, None
        self.embed = nn.Parameter(torch.zeros(c.vocab_size, self.w))
        avs_layers = c.avs_layers if avs_layers is None else avs_layers
        shared = c.shared_colors if shared_colors is None else shared_colors
        self.layers = nn.ModuleList(_ShareLayer(c, i, color_offset, comm, exchange_impl, overlap_chunks,
                                                avs=i in avs_layers, shared=shared) for i in range(c.n_layers))
        self.norm_f = nn.Parameter(torch.ones(self.w))
        self.lm_head = nn.Parameter(torch.zeros(self.vb, c.dim))      # this rank's vocabulary block, full width
        self.block_head = nn.Parameter(torch.zeros(self.n, self.w))   # this rank's columns of p(block)
        self.register_buffer("vocab_perm", None if vocab_perm is None else vocab_perm.clone())

    def init_weights(self, seed: int):
        """Random initial weights. Each rank draws from its own seed (rank-specific shares)."""
        g = torch.Generator().manual_seed(seed * 1_000_003 + self.rank)
        with torch.no_grad():
            for p in (self.embed, self.lm_head, self.block_head):
                p.copy_(torch.randn(p.shape, generator=g) * 0.02)
        torch.manual_seed(seed * 1_000_003 + self.rank)
        for layer in self.layers:
            layer.init_weights()

    @torch.no_grad()
    def load_from_reference(self, ref: ShardPPAReference) -> None:
        g, w, vb = self.rank, self.w, self.vb
        cols = slice(g * w, (g + 1) * w)
        self.embed.copy_(ref.embed[:, cols])
        self.norm_f.copy_(ref.norm_f[cols])
        self.lm_head.copy_(ref.lm_head[g * vb:(g + 1) * vb])
        self.block_head.copy_(ref.block_head[:, cols])
        for mine, src in zip(self.layers, ref.layers, strict=True):
            if mine.avs != src.avs:
                raise ValueError("AVS layers differ between this model and the reference")
            for k in _layer_keys(mine.avs):
                getattr(mine, k).copy_(getattr(src, k)[:, g])
            for k in _AVS_SHARE_KEYS if mine.avs else ():
                getattr(mine, k).copy_(getattr(src, k)[g])
            if mine.shared != bool(getattr(src, "shared", ())):
                raise ValueError("shared + own weights differ between this model and the reference")
            for k in _layer_keys(mine.avs) if mine.shared else ():
                getattr(mine, "s_" + k).copy_(getattr(src, "s_" + k)[g])
            mine.n1.copy_(src.n1[g])
            mine.n2.copy_(src.n2[g])

    def reference_grads(self, ref: ShardPPAReference) -> dict:
        """The reference's gradients cut to this rank's parameters (same names as named_parameters())."""
        g, w, vb = self.rank, self.w, self.vb
        cols = slice(g * w, (g + 1) * w)
        out = {"embed": ref.embed.grad[:, cols], "norm_f": ref.norm_f.grad[cols],
               "lm_head": ref.lm_head.grad[g * vb:(g + 1) * vb], "block_head": ref.block_head.grad[:, cols]}
        for i, src in enumerate(ref.layers):
            for k in _layer_keys(src.avs):
                out[f"layers.{i}.{k}"] = getattr(src, k).grad[:, g]
            for k in _AVS_SHARE_KEYS if src.avs else ():
                out[f"layers.{i}.{k}"] = getattr(src, k).grad[g]
            for k in _layer_keys(src.avs) if getattr(src, "shared", ()) else ():
                out[f"layers.{i}.s_{k}"] = getattr(src, "s_" + k).grad[g]
            out[f"layers.{i}.n1"] = src.n1.grad[g]
            out[f"layers.{i}.n2"] = src.n2.grad[g]
        return out

    @torch.no_grad()
    def reference_state(self) -> dict | None:
        """Gather every rank's share into one ShardPPAReference state dict (the inverse of load_from_reference), for
        sampling on one GPU and for uploads. Every rank must call it; rank 0 gets the dict, the others None.
        Without a process group (one process) it returns this rank's parts as a one-share model would hold them."""
        mine = {k: v.detach().cpu() for k, v in self.state_dict().items()}
        parts = [None] * self.n if self.rank == 0 else None
        if group_active():
            dist.gather_object(mine, parts, dst=0)
        else:
            parts = [mine]
        if self.rank != 0:
            return None
        out = {"embed": torch.cat([p["embed"] for p in parts], 1),
               "norm_f": torch.cat([p["norm_f"] for p in parts], 0),
               "lm_head": torch.cat([p["lm_head"] for p in parts], 0),
               "block_head": torch.cat([p["block_head"] for p in parts], 1)}
        if mine.get("vocab_perm") is not None:
            out["vocab_perm"] = parts[0]["vocab_perm"]
        for i, layer in enumerate(self.layers):
            for k in _layer_keys(layer.avs):
                out[f"layers.{i}.{k}"] = torch.stack([p[f"layers.{i}.{k}"] for p in parts], 1)
            for k in (_layer_keys(layer.avs) if layer.shared else ()):
                out[f"layers.{i}.s_{k}"] = torch.stack([p[f"layers.{i}.s_{k}"] for p in parts], 0)
            for k in ("n1", "n2") + (_AVS_SHARE_KEYS if layer.avs else ()):
                out[f"layers.{i}.{k}"] = torch.stack([p[f"layers.{i}.{k}"] for p in parts], 0)
        return out

    def forward(self, ids, targets):
        return self.head_loss(self.trunk(ids), targets)

    def trunk(self, ids):
        """ids [B, T] -> this rank's slice of the state after all layers, [B, T, w].

        The documents that share a color are the same in every layer (only the color rotates), so the tokens are put
        into color-group layout once here and back once at the end, not in every layer."""
        bsz, t = ids.shape
        n, w, doc = self.n, self.w, self.c.doc_len
        per = t // doc // n
        x = F.embedding(ids, self.embed)
        cos, sin = rope_tables(t, self.c.head_dim, self.c.rope_base, ids.device, x.dtype)
        cg = cos.view(per, n, doc, -1).permute(1, 0, 2, 3)
        sg = sin.view(per, n, doc, -1).permute(1, 0, 2, 3)
        c6, s6 = cg[:, None, :, :, None, :], sg[:, None, :, :, None, :]
        xs = x.view(bsz, per, n, doc, w).permute(2, 0, 1, 3, 4).reshape(n, bsz * per * doc, w)
        for layer in self.layers:
            if self.recompute and torch.is_grad_enabled():
                xs = checkpoint(layer, xs, c6, s6, bsz, per, doc, use_reentrant=False,
                                preserve_rng_state=False)   # no randomness in the model; works in CUDA graphs
            else:
                xs = layer(xs, c6, s6, bsz, per, doc)
        return xs.view(n, bsz, per, doc, w).permute(1, 2, 0, 3, 4).reshape(bsz, t, w)

    def head_loss(self, x, targets):
        """x [B, T, w] -> mean loss: final RMSNorm, p(block), routing to the block owner, the word inside the block."""
        b, t, _ = x.shape
        c, n, w = self.c, self.n, self.w
        xl = x.reshape(b * t, w)
        ss = sum_across(xl.pow(2).sum(-1, keepdim=True))                     # full-width RMS: one number per token
        h = xl * torch.rsqrt(ss / c.dim + c.norm_eps) * self.norm_f
        tgt = targets.reshape(-1)
        if self.vocab_perm is not None:
            tgt = self.vocab_perm[tgt]
        tb, acc = tgt // self.vb, torch.promote_types(h.dtype, torch.float32)
        logits_b = sum_values(h @ self.block_head.t())                       # N numbers per token
        block_sum = F.cross_entropy(logits_b.to(acc), tb, reduction="sum")
        # route each row to its block's owner at one static capacity: a row's place comes from a running count,
        # rows past the capacity go to a dump slot
        r = h.shape[0]
        cap = self.vocab_cap or r
        oh = tb.unsqueeze(0) == torch.arange(n, device=h.device).unsqueeze(1)
        pos = oh.to(torch.int32).cumsum(1).gather(0, tb.unsqueeze(0)).squeeze(0).long() - 1
        keep = pos < cap
        slot = torch.where(keep, tb * cap + pos, torch.full_like(pos, n * cap))
        self.dropped = (~keep).sum()
        send = h.new_zeros(n * cap + 1, w).index_copy(0, slot, h)[:-1]
        recv = exchange(send, n, self.comm, self.exchange_impl)
        hfull = recv.view(n, cap, w).transpose(0, 1).reshape(cap, c.dim)
        rows = torch.full((n * cap + 1,), r, dtype=torch.long, device=h.device).scatter_(
            0, slot, torch.arange(r, device=h.device))[self.rank * cap:(self.rank + 1) * cap]
        valid = rows < r
        tw = torch.cat([tgt, tgt.new_zeros(1)]).index_select(0, rows) - self.rank * self.vb
        tw = torch.where(valid, tw, torch.zeros_like(tw))
        vf = valid.to(acc)

        def block_loss(hh, tt, vv):
            ce = F.cross_entropy(_vocab_logits(hh, self.lm_head, self.fp8_head).to(acc), tt, reduction="none")
            return (ce * vv).sum()

        rows_per = self.head_chunk_rows
        if rows_per and cap > rows_per and torch.is_grad_enabled():
            within = sum(checkpoint(block_loss, hh, tt, vv, use_reentrant=False, preserve_rng_state=False)
                         for hh, tt, vv in zip(hfull.split(rows_per), tw.split(rows_per), vf.split(rows_per)))
        else:
            within = block_loss(hfull, tw, vf)
        within = sum_values(within.reshape(1)).reshape(())
        return (block_sum + within) / tgt.numel()
