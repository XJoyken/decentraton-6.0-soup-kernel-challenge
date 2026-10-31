"""
Unit test for Fused RoPE kernel.
Run on Kaggle GPU: python -m pytest solution/test_rope.py -q
"""
import pytest
import torch


def rotate_half_ref(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_ref(x, cos, sin):
    return (x * cos) + (rotate_half_ref(x) * sin)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("num_heads", [12, 2])
def test_rope_forward_backward_gpu(dtype, num_heads):
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")

    from solution.rope import FastRoPEFn

    torch.manual_seed(42)
    B, H, S, D = 2, num_heads, 128, 128

    # Synthetic inputs
    x_ref = torch.randn(B, H, S, D, device="cuda", dtype=dtype, requires_grad=True)
    x_test = x_ref.detach().clone().requires_grad_(True)

    # cos and sin: shape [B, 1, S, D]
    cos = torch.randn(B, 1, S, D, device="cuda", dtype=dtype)
    sin = torch.randn(B, 1, S, D, device="cuda", dtype=dtype)

    # Reference forward
    cos_exp = cos.expand(B, H, S, D)
    sin_exp = sin.expand(B, H, S, D)
    out_ref = apply_rope_ref(x_ref, cos_exp, sin_exp)

    # Fast forward
    out_test = FastRoPEFn.apply(x_test, cos, sin)

    tol = 3e-3 if dtype == torch.float16 else 1e-5
    torch.testing.assert_close(out_test.float(), out_ref.float(), rtol=tol, atol=tol)

    # Backward
    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)
    out_test.backward(grad_out)

    torch.testing.assert_close(x_test.grad.float(), x_ref.grad.float(), rtol=tol, atol=tol)


def test_rope_cpu():
    from solution.rope import FastRoPEFn, fast_apply_rotary_pos_emb

    torch.manual_seed(42)
    B, H, S, D = 2, 4, 16, 32

    x = torch.randn(B, H, S, D, requires_grad=True)
    cos = torch.randn(B, 1, S, D)
    sin = torch.randn(B, 1, S, D)

    cos_exp = cos.expand(B, H, S, D)
    sin_exp = sin.expand(B, H, S, D)
    ref = apply_rope_ref(x, cos_exp, sin_exp)

    out = FastRoPEFn.apply(x, cos, sin)
    torch.testing.assert_close(out, ref)

    grad = torch.randn_like(ref)
    out.backward(grad)
    assert x.grad is not None

    # Test fast_apply_rotary_pos_emb
    q = torch.randn(B, H, S, D)
    k = torch.randn(B, 2, S, D)
    cos_3d = torch.randn(B, S, D)
    sin_3d = torch.randn(B, S, D)
    q_emb, k_emb = fast_apply_rotary_pos_emb(q, k, cos_3d, sin_3d)
    assert q_emb.shape == q.shape
    assert k_emb.shape == k.shape


def test_rope_cpu_no_grad_and_empty():
    from solution.rope import FastRoPEFn, fast_apply_rotary_pos_emb

    torch.manual_seed(42)
    B, H, S, D = 2, 4, 16, 32
    # No grad
    x_nograd = torch.randn(B, H, S, D, requires_grad=False)
    cos = torch.randn(B, 1, S, D)
    sin = torch.randn(B, 1, S, D)
    out = FastRoPEFn.apply(x_nograd, cos, sin)
    assert not out.requires_grad

    # Empty batch
    x_empty = torch.empty(0, H, S, D, requires_grad=True)
    out_empty = FastRoPEFn.apply(x_empty, cos[:0], sin[:0])
    assert out_empty.shape == (0, H, S, D)
    out_empty.sum().backward()
    assert x_empty.grad.shape == (0, H, S, D)

    # Empty batch with unsliced cos/sin
    x_empty2 = torch.empty(0, H, S, D, requires_grad=True)
    out_empty2 = FastRoPEFn.apply(x_empty2, cos, sin)
    assert out_empty2.shape == (0, H, S, D)
    out_empty2.sum().backward()
    assert x_empty2.grad.shape == (0, H, S, D)

    if torch.cuda.is_available():
        x_empty_cuda = torch.empty(0, H, S, D, device="cuda", requires_grad=True)
        out_empty_cuda = FastRoPEFn.apply(x_empty_cuda, cos[:0].cuda(), sin[:0].cuda())
        assert out_empty_cuda.shape == (0, H, S, D)
        out_empty_cuda.sum().backward()
        assert x_empty_cuda.grad.shape == (0, H, S, D)

        x_empty_cuda2 = torch.empty(0, H, S, D, device="cuda", requires_grad=True)
        out_empty_cuda2 = FastRoPEFn.apply(x_empty_cuda2, cos.cuda(), sin.cuda())
        assert out_empty_cuda2.shape == (0, H, S, D)
        out_empty_cuda2.sum().backward()
        assert x_empty_cuda2.grad.shape == (0, H, S, D)

    # 2D cos and sin
    q = torch.randn(B, H, S, D)
    k = torch.randn(B, 2, S, D)
    cos_2d = torch.randn(S, D)
    sin_2d = torch.randn(S, D)
    q_emb, k_emb = fast_apply_rotary_pos_emb(q, k, cos_2d, sin_2d)
    assert q_emb.shape == q.shape
    assert k_emb.shape == k.shape

