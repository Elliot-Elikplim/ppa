"""FP8 vocabulary matmul. On a GPU with FP8 tensor cores: close to bf16 (output and gradients), and a wrong scale is
caught (negative control). Everywhere: it refuses a device without FP8 instead of silently falling back."""
import pytest
import torch
import torch.nn.functional as F

from ppa_train.model.fp8 import fp8_matmul_t, fp8_supported

gpu_fp8 = pytest.mark.skipif(not fp8_supported(), reason="needs a GPU with FP8 tensor cores (compute capability 8.9+)")


def _compare(scale_mult=1.0, m=1000, k=2048, n=4096):
    g = torch.Generator().manual_seed(0)
    x0 = torch.randn(m, k, generator=g).cuda().bfloat16()
    w0 = (torch.randn(n, k, generator=g) * 0.02).cuda().bfloat16()
    gy = torch.randn(m, n, generator=g).cuda().bfloat16()
    out = []
    for fn in (lambda x, w: x @ w.t(), lambda x, w: fp8_matmul_t(x, w, scale_mult)):
        x, w = x0.clone().requires_grad_(), w0.clone().requires_grad_()
        y = fn(x, w)
        y.backward(gy)
        out.append((y.detach().float(), x.grad.float(), w.grad.float()))
    (yb, gxb, gwb), (yf, gxf, gwf) = out
    rel = ((yf - yb).norm() / yb.norm()).item()
    cos = [F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item() for a, b in ((gxf, gxb), (gwf, gwb))]
    return rel, cos


@gpu_fp8
def test_fp8_close_to_bf16():
    rel, cos = _compare()
    assert rel < 0.05 and min(cos) > 0.99, (rel, cos)


@gpu_fp8
def test_fp8_negative_control_wrong_scale():
    rel, _ = _compare(scale_mult=2.0)
    assert rel > 0.5


def test_fp8_refuses_unsupported_device():
    with pytest.raises(RuntimeError):
        fp8_matmul_t(torch.randn(16, 32), torch.randn(16, 32))
