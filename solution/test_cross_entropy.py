"""
Unit test for Fused Cross-Entropy kernel.
Run on Kaggle GPU: python -m pytest solution/test_cross_entropy.py -q
"""
import pytest
import torch
import torch.nn.functional as F


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_fused_cross_entropy_forward_backward_gpu(dtype, reduction):
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")

    from solution.cross_entropy import fused_cross_entropy

    torch.manual_seed(42)
    N, V = 64, 1024  # batch size * seq_len, vocab size

    # Logits
    logits_ref = torch.randn(N, V, device="cuda", dtype=dtype, requires_grad=True)
    logits_test = logits_ref.detach().clone().requires_grad_(True)

    # Targets with some ignore_index (-100)
    targets = torch.randint(0, V, (N,), device="cuda")
    targets[::4] = -100

    # Reference PyTorch CE
    loss_ref = F.cross_entropy(logits_ref.float(), targets, ignore_index=-100, reduction=reduction)

    # Fast Triton CE
    losses_test = fused_cross_entropy(logits_test, targets, ignore_index=-100)
    if reduction == "mean":
        valid = (targets != -100).sum().clamp(min=1)
        loss_test = losses_test.sum() / valid
    else:
        loss_test = losses_test.sum()

    tol = 2e-3 if dtype == torch.float16 else 1e-4
    torch.testing.assert_close(loss_test.float(), loss_ref.float(), rtol=tol, atol=tol)

    # Backward
    loss_ref.backward()
    loss_test.backward()

    torch.testing.assert_close(logits_test.grad.float(), logits_ref.grad.float(), rtol=tol, atol=tol)


def test_fused_cross_entropy_3d_and_cpu():
    from solution.cross_entropy import fused_cross_entropy

    torch.manual_seed(42)
    B, S, V = 2, 8, 32
    logits_cpu = torch.randn(B, S, V, requires_grad=True)
    targets_cpu = torch.randint(0, V, (B, S))
    targets_cpu[0, 1] = -100

    loss_ref = F.cross_entropy(logits_cpu.float().view(-1, V), targets_cpu.view(-1), ignore_index=-100, reduction="none").view(B, S)
    loss_test = fused_cross_entropy(logits_cpu, targets_cpu, ignore_index=-100)

    assert loss_test.shape == (B, S)
    torch.testing.assert_close(loss_test, loss_ref)

    loss_ref.sum().backward()
    loss_test.sum().backward()
    assert logits_cpu.grad is not None
    assert logits_cpu.grad.shape == (B, S, V)


def test_fused_cross_entropy_all_ignored_and_patches():
    import math
    from solution.cross_entropy import fused_cross_entropy, patch_qwen2_loss

    patch_qwen2_loss()
    torch.manual_seed(42)
    B, S, V = 2, 4, 16
    logits = torch.randn(B, S, V, requires_grad=True)
    # All targets are ignored (-100)
    targets_all_ignored = torch.full((B, S), -100, dtype=torch.long)
    loss = fused_cross_entropy(logits, targets_all_ignored, ignore_index=-100)
    assert loss.shape == (B, S)
    assert (loss == 0.0).all()

    # Backward on zero loss should yield zero grad
    loss.sum().backward()
    assert logits.grad is not None
    assert (logits.grad == 0.0).all()

    # Test nn.CrossEntropyLoss with all ignored
    ce = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="mean")
    l = ce(logits.view(-1, V), targets_all_ignored.view(-1))
    assert math.isnan(l.item()) or l.item() == 0.0
    if l.item() == 0.0:
        logits.grad = None
        l.backward()
        assert logits.grad is not None
        assert (logits.grad == 0.0).all()

    # Test empty batch
    logits_empty = torch.empty(0, V, requires_grad=True)
    targets_empty = torch.empty(0, dtype=torch.long)
    l_empty = fused_cross_entropy(logits_empty, targets_empty)
    assert l_empty.shape == (0,)

    if torch.cuda.is_available():
        logits_cuda = torch.randn(B, S, V, device="cuda", requires_grad=True)
        targets_cuda = torch.full((B, S), -100, dtype=torch.long, device="cuda")
        loss_cuda = fused_cross_entropy(logits_cuda, targets_cuda, ignore_index=-100)
        assert loss_cuda.shape == (B, S)
        assert (loss_cuda == 0.0).all()
        loss_cuda.sum().backward()
        assert logits_cuda.grad is not None
        assert (logits_cuda.grad == 0.0).all()

        logits_cuda.grad = None
        l_cuda = ce(logits_cuda.view(-1, V), targets_cuda.view(-1))
        assert l_cuda.item() == 0.0
        l_cuda.backward()
        assert logits_cuda.grad is not None
        assert (logits_cuda.grad == 0.0).all()

        logits_empty_cuda = torch.empty(0, V, device="cuda", requires_grad=True)
        targets_empty_cuda = torch.empty(0, dtype=torch.long, device="cuda")
        l_empty_cuda = fused_cross_entropy(logits_empty_cuda, targets_empty_cuda)
        assert l_empty_cuda.shape == (0,)


