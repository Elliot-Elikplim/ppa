"""AVS (ANITE Void Scan) in the reference ShardPPA.

1. The chunkwise scan equals a plain step-by-step recurrence h_t = dA_t h_(t-1) + xs_t (negative control: a
   perturbed input is caught as different).
2. A hybrid model (AVS layers plus one full-attention anchor layer) is causal: changing a later token never changes an
   earlier position's output (negative control: changing an earlier token does change later outputs).
3. A hybrid model trains: loss falls on a repeating pattern.
"""
import torch
import torch.nn.functional as F

from ppa_train.config import ModelConfig
from ppa_train.model.layers import rms_norm, rope_tables
from ppa_train.model.shard import ShardPPAReference, avs_scan


def _loop(dA, xs):
    h, out = torch.zeros_like(xs[:, 0]), []
    for t in range(xs.shape[1]):
        h = dA[:, t] * h + xs[:, t]
        out.append(h)
    return torch.stack(out, 1)


def test_scan_equals_loop():
    g = torch.Generator().manual_seed(0)
    dA = torch.rand(2, 256, 12, generator=g, dtype=torch.float64)
    xs = torch.randn(2, 256, 12, generator=g, dtype=torch.float64)
    ref = _loop(dA, xs)
    assert torch.allclose(avs_scan(dA, xs), ref, atol=1e-10)
    xs2 = xs.clone()
    xs2[0, 100, 3] += 1.0
    assert not torch.allclose(avs_scan(dA, xs2), ref, atol=1e-6)


def _model(seed=0):
    torch.manual_seed(seed)
    c = ModelConfig(n_shares=4, dim=128, n_layers=4, vocab_size=1024, doc_len=64, attention="full")
    return ShardPPAReference(c, avs_layers=(0, 1, 2), shared_colors=("attn", "mix", "ffn")).double()


def _hidden(m, ids):
    """Final normed hidden states [B*T, dim]: the same steps as ShardPPAReference.forward, without the head."""
    c, (b, t) = m.c, ids.shape
    x = F.embedding(ids, m.embed).view(b, t, m.n, m.w)
    cos, sin = rope_tables(t, c.head_dim, c.rope_base, ids.device, x.dtype)
    for layer in m.layers:
        x = layer(x, cos, sin, c.doc_len, t)
    return rms_norm(x.reshape(b * t, c.dim), m.norm_f, c.norm_eps)


def test_hybrid_is_causal():
    m = _model()
    ids = torch.randint(0, 1024, (1, 256), generator=torch.Generator().manual_seed(1))
    base = _hidden(m, ids)
    late = ids.clone()
    late[0, 200] = (late[0, 200] + 1) % 1024
    assert torch.allclose(_hidden(m, late)[:200], base[:200], atol=1e-12)
    early = ids.clone()
    early[0, 10] = (early[0, 10] + 1) % 1024
    assert not torch.allclose(_hidden(m, early)[11:], base[11:], atol=1e-6)


def test_hybrid_trains():
    m = _model().float()
    ids = torch.arange(257).remainder(37).unsqueeze(0)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = None
    for _ in range(40):
        loss = m(ids[:, :-1], ids[:, 1:])
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first * 0.5


def test_scan_gradient_equals_autograd_of_the_loop():
    """The scan's own backward equals autograd through the plain recurrence (float64); negative control: a wrong
    upstream gradient gives different results."""
    g = torch.Generator().manual_seed(4)
    dA = torch.rand(2, 128, 6, generator=g, dtype=torch.float64).requires_grad_()
    xs = torch.randn(2, 128, 6, generator=g, dtype=torch.float64).requires_grad_()
    up = torch.randn(2, 128, 6, generator=g, dtype=torch.float64)
    ga, gx = torch.autograd.grad((avs_scan(dA, xs) * up).sum(), (dA, xs))
    ra, rx = torch.autograd.grad((_loop(dA, xs) * up).sum(), (dA, xs))
    assert torch.allclose(ga, ra, atol=1e-10) and torch.allclose(gx, rx, atol=1e-10)
    wa, _ = torch.autograd.grad((avs_scan(dA, xs) * (up + 1)).sum(), (dA, xs))
    assert not torch.allclose(wa, ra, atol=1e-6)


def test_avs_core_gradient_equals_autograd():
    """The fused AVS core's own backward equals autograd through the plain formula (float64), for every input and
    parameter; negative control: a different upstream gradient is caught."""
    import torch.nn.functional as F
    from ppa_train.model.shard import avs_core
    g = torch.Generator().manual_seed(5)
    B, T, C = 2, 64, 6
    ins = [torch.randn(B, T, C, generator=g, dtype=torch.float64).requires_grad_() for _ in range(5)]
    prm = [torch.randn(C, generator=g, dtype=torch.float64).requires_grad_() for _ in range(3)]
    up = torch.randn(B, T, C, generator=g, dtype=torch.float64)

    def plain(xc, dtr, bv, cv, z, dt_bias, log_A, D):
        dt = F.softplus(dtr + dt_bias)
        dA = torch.exp(-torch.exp(log_A) * dt)
        return (cv * _loop(dA, dt * bv * xc) + D * xc) * F.silu(z)

    got = torch.autograd.grad((avs_core(*ins, *prm) * up).sum(), ins + prm)
    ref = torch.autograd.grad((plain(*ins, *prm) * up).sum(), ins + prm)
    assert torch.allclose(avs_core(*ins, *prm), plain(*ins, *prm), atol=1e-10)
    for a, b in zip(got, ref):
        assert torch.allclose(a, b, atol=1e-9), (a - b).abs().max()
    wrong = torch.autograd.grad((avs_core(*ins, *prm) * (up + 1)).sum(), ins[0])[0]
    assert not torch.allclose(wrong, ref[0], atol=1e-6)
