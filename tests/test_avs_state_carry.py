"""AVS state carry: a long sequence run window by window must equal one pass over the whole sequence.

Needed for training drawings of millions of tokens in fixed windows (ppa-svg decision record 0003).
Checks, in float64: outputs equal; gradients of every input equal when the windows form one graph; the final state
equals the state at the last token; with the carried state detached, gradients inside the last window still equal
the full pass. Negative control: without the carried state the second window's output differs.
"""
import torch

from ppa_train.model.shard import avs_core

B, T, C, W = 2, 64, 6, 24          # W: window length (multiple of the scan chunk 8)


def inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
    xs = [r(B, T, C).requires_grad_() for _ in range(5)]                      # xc, dtr, bv, cv, z
    params = [(0.1 * r(C)).requires_grad_(), (0.3 * r(C)).requires_grad_(), r(C).requires_grad_()]
    return xs, params


def full(xs, params):
    return avs_core(*xs, *params, return_state=True)


def windows(xs, params, detach=False):
    ys, h = [], None
    for s in range(0, T, W):
        part = [x[:, s:s + W] for x in xs]
        y, h = avs_core(*part, *params, h0=h, return_state=True)
        if detach:
            h = h.detach()
        ys.append(y)
    return torch.cat(ys, 1), h


def test_windows_equal_one_pass_forward():
    xs, params = inputs()
    (y_full, h_full), (y_win, h_win) = full(xs, params), windows(xs, params)
    assert torch.allclose(y_full, y_win, atol=1e-12, rtol=0)
    assert torch.allclose(h_full, h_win, atol=1e-12, rtol=0)


def test_windows_equal_one_pass_gradients():
    xs, params = inputs(1)
    w = torch.randn(B, T, C, dtype=torch.float64)
    y, h = full(xs, params)
    g_full = torch.autograd.grad((y * w).sum() + h.sum(), xs + params)
    y, h = windows(xs, params)
    g_win = torch.autograd.grad((y * w).sum() + h.sum(), xs + params)
    for a, b in zip(g_full, g_win):
        assert torch.allclose(a, b, atol=1e-10, rtol=0)


def test_detached_carry_keeps_last_window_gradients():
    xs, params = inputs(2)
    last = (T - 1) // W * W                                                  # start of the last window
    y, _ = full(xs, params)
    g_full = torch.autograd.grad(y[:, last:].sum(), xs)
    y, _ = windows(xs, params, detach=True)
    g_win = torch.autograd.grad(y[:, last:].sum(), xs)
    for a, b in zip(g_full, g_win):
        assert torch.allclose(a[:, last:], b[:, last:], atol=1e-10, rtol=0)
        assert b[:, :last].abs().max() == 0                                  # nothing flows past the cut


def test_negative_control_without_carry_differs():
    xs, params = inputs(3)
    y_full, _ = full(xs, params)
    second = [x[:, W:2 * W] for x in xs]
    y_fresh = avs_core(*second, *params)                                     # starts from zero, no carry
    assert (y_full[:, W:2 * W] - y_fresh).abs().max() > 1e-3


def _layer(seed=5):
    from ppa_train.config import ModelConfig
    from ppa_train.model.shard import _ReferenceLayer
    torch.manual_seed(seed)
    c = ModelConfig(n_shares=2, dim=64, n_layers=2, vocab_size=256, doc_len=8)
    layer = _ReferenceLayer(c, 1, avs=True).double()
    with torch.no_grad():                                  # non-trivial scan: larger steps than the default init
        layer.dt_bias.fill_(0.5)
        layer.log_A.normal_(0, 0.3)
    return c, layer


def test_layer_windows_equal_one_pass():
    """A whole AVS layer (conv, scan, colors, mixes, FFN) in windows of 4 segments equals one pass of 8."""
    c, layer = _layer()
    x = torch.randn(2, 64, c.n_shares, c.width, dtype=torch.float64, requires_grad=True)
    y_full = layer(x, None, None, c.doc_len, 64)
    g_full = torch.autograd.grad(y_full.square().sum(), [x] + list(layer.parameters()))
    layer.carry, layer.state = True, None
    y_win = torch.cat([layer(x[:, s:s + 32], None, None, c.doc_len, 32) for s in (0, 32)], 1)
    g_win = torch.autograd.grad(y_win.square().sum(), [x] + list(layer.parameters()))
    assert torch.allclose(y_full, y_win, atol=1e-12, rtol=0)
    for a, b in zip(g_full, g_win):
        assert torch.allclose(a, b, atol=1e-10, rtol=0)


def test_layer_negative_control_without_carry_differs():
    c, layer = _layer(6)
    x = torch.randn(2, 64, c.n_shares, c.width, dtype=torch.float64)
    y_full = layer(x, None, None, c.doc_len, 64)
    y_fresh = layer(x[:, 32:], None, None, c.doc_len, 32)                     # second window, no carry
    assert (y_full[:, 32:] - y_fresh).abs().max() > 1e-6


def test_default_is_unchanged():
    xs, params = inputs(4)
    y_old = avs_core(*xs, *params)
    y_new, _ = avs_core(*xs, *params, h0=torch.zeros(B, C, dtype=torch.float64), return_state=True)
    assert torch.equal(y_old, y_new)
