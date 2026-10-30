"""Проверка RMSNorm-кернела против формулы HF. Запуск на GPU: python -m pytest solution -q"""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def ref_rmsnorm(x, w, eps):
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(dt)


@pytest.mark.parametrize("xdtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("wdtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("train_w", [False, True])
def test_rmsnorm(xdtype, wdtype, train_w):
    from solution.rms_norm import FastRMSNormFn
    torch.manual_seed(0)
    D, eps = 1536, 1e-6
    x1 = torch.randn(4, 77, D, device="cuda", dtype=xdtype, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    w1 = (torch.randn(D, device="cuda") * 0.5 + 1).to(wdtype).requires_grad_(train_w)
    w2 = w1.detach().clone().requires_grad_(train_w)
    y_ref = ref_rmsnorm(x1, w1, eps)
    y = FastRMSNormFn.apply(x2, w2, eps)
    assert y.dtype == y_ref.dtype
    tol = 2e-3 if xdtype == torch.float16 else 1e-4
    torch.testing.assert_close(y.float(), y_ref.float(), rtol=tol, atol=tol)
    g = torch.randn_like(y_ref)
    y_ref.backward(g)
    y.backward(g.clone())
    gtol = 1e-2 if xdtype == torch.float16 else 1e-4
    torch.testing.assert_close(x2.grad.float(), x1.grad.float(), rtol=gtol, atol=gtol)
    if train_w:
        torch.testing.assert_close(w2.grad.float(), w1.grad.float(), rtol=2e-2, atol=2e-2)
