"""Проверка Fused Linear+CE (loss, градиент, энтропия, top-1) против полных логитов PyTorch."""
import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_linear_ce_matches_torch():
    from solution.cross_entropy import linear_ce
    torch.manual_seed(0)
    M, D, V = 600, 1536, 151936
    W = (torch.randn(V, D, device="cuda") * 0.02).half()
    h1 = torch.randn(M, D, device="cuda", dtype=torch.float16, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    y = torch.randint(0, V, (M,), device="cuda")
    y[::5] = -100

    logits = (h1 @ W.t()).float()
    ref_rows = F.cross_entropy(logits, y, ignore_index=-100, reduction="none")
    ref_sum = ref_rows.sum()
    ref_sum.backward()
    logp = logits.detach().log_softmax(-1)
    ref_ent = -(logp.exp() * logp).sum(-1)
    ref_hit = ((logits.detach().argmax(-1) == y) & (y != -100)).float()

    s, rows, ent, hit = linear_ce(h2, W, y)
    s.backward()
    assert abs(s.item() - ref_sum.item()) / ref_sum.item() < 1e-3
    torch.testing.assert_close(rows, ref_rows, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(ent, ref_ent, rtol=2e-3, atol=2e-3)
    assert (hit != ref_hit).float().mean() < 0.01      # расхождения только на ничьих fp16
    cos = F.cosine_similarity(h2.grad.flatten().float(), h1.grad.flatten().float(), dim=0)
    assert cos > 0.999, cos


def test_linear_ce_memory():
    from solution.cross_entropy import linear_ce
    M, D, V = 2048, 1536, 151936
    W = (torch.randn(V, D, device="cuda") * 0.02).half()
    h = torch.randn(M, D, device="cuda", dtype=torch.float16, requires_grad=True)
    y = torch.randint(0, V, (M,), device="cuda")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    linear_ce(h, W, y)[0].backward()
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    print(f"\nпик сверх базы: {peak:.0f} МиБ (наивно > 1200 МиБ только на fp32-логиты)")
    assert peak < 700
