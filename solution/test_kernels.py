"""Correctness of your kernels against plain PyTorch, forward and backward.

Run on a GPU: `python -m pytest solution -q`. Add a test like this for every kernel you write.
"""

import pytest
import torch

TOLERANCE = {torch.float16: 2e-3, torch.float32: 1e-4}


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(4, 512, 8960), (3, 77, 1001)])
def test_swiglu_matches_pytorch_gpu(dtype, shape):
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")

    from solution.swiglu import swiglu

    torch.manual_seed(0)
    gate = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    up = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    grad = torch.randn(shape, device="cuda", dtype=dtype)

    ref = torch.nn.functional.silu(gate.float()) * up.float()
    ref.backward(grad.float())
    ref_dgate, ref_dup = gate.grad.float(), up.grad.float()
    gate.grad = up.grad = None

    out = swiglu(gate, up)
    out.backward(grad)
    tol = TOLERANCE[dtype]
    torch.testing.assert_close(out.float(), ref, rtol=tol, atol=tol)
    torch.testing.assert_close(gate.grad.float(), ref_dgate, rtol=tol, atol=tol)
    torch.testing.assert_close(up.grad.float(), ref_dup, rtol=tol, atol=tol)


def test_swiglu_cpu():
    from solution.swiglu import swiglu

    torch.manual_seed(0)
    shape = (2, 4, 16)
    gate = torch.randn(shape, requires_grad=True)
    up = torch.randn(shape, requires_grad=True)
    grad = torch.randn(shape)

    ref = torch.nn.functional.silu(gate.float()) * up.float()
    ref.backward(grad.float())
    ref_dgate, ref_dup = gate.grad.float(), up.grad.float()
    gate.grad = up.grad = None

    out = swiglu(gate, up)
    out.backward(grad)
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(gate.grad, ref_dgate)
    torch.testing.assert_close(up.grad, ref_dup)


def test_swiglu_cpu_edge_cases():
    from solution.swiglu import swiglu

    torch.manual_seed(0)
    shape = (2, 4, 16)
    # Neither requires grad
    gate = torch.randn(shape, requires_grad=False)
    up = torch.randn(shape, requires_grad=False)
    out = swiglu(gate, up)
    assert not out.requires_grad

    # Empty tensor
    gate_empty = torch.empty((0, 16), requires_grad=True)
    up_empty = torch.empty((0, 16), requires_grad=True)
    out_empty = swiglu(gate_empty, up_empty)
    assert out_empty.shape == (0, 16)
    out_empty.sum().backward()
    assert gate_empty.grad.shape == (0, 16)
    assert up_empty.grad.shape == (0, 16)

