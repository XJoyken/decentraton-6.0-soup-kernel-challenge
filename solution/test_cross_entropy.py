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
    logits_cpu.grad = None

    # Test out-of-bounds targets with 2D targets and backward
    targets_oob = targets_cpu.clone()
    targets_oob[0, 2] = V + 10  # out-of-bounds target index
    loss_oob = fused_cross_entropy(logits_cpu, targets_oob, ignore_index=-100)
    assert not torch.isnan(loss_oob).any()
    loss_oob.sum().backward()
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


def test_custom_for_causal_lm_loss():
    from solution.cross_entropy import custom_for_causal_lm_loss

    torch.manual_seed(42)
    B, S, V = 2, 8, 32
    logits = torch.randn(B, S, V, requires_grad=True)
    labels = torch.randint(0, V, (B, S))
    labels[0, 3] = -100

    # 1. Reference HF ForCausalLMLoss (mean reduction)
    s_logits = logits.float()[..., :-1, :].contiguous()
    s_labels = labels[..., 1:].contiguous()
    ref_loss = F.cross_entropy(s_logits.view(-1, V), s_labels.view(-1), ignore_index=-100)

    # Test custom_for_causal_lm_loss against reference
    test_loss = custom_for_causal_lm_loss(logits, labels, vocab_size=V)
    torch.testing.assert_close(test_loss, ref_loss)

    # Test with vocab_size != V to ensure no crash / no out-of-bounds error
    test_loss_smaller = custom_for_causal_lm_loss(logits, labels, vocab_size=V - 2)
    assert not torch.isnan(test_loss_smaller)
    assert test_loss_smaller.item() > 0.0
    test_loss_smaller.backward()
    assert logits.grad is not None
    assert not torch.isnan(logits.grad).any()
    logits.grad = None

    ref_loss.backward()
    ref_grad = logits.grad.clone()
    logits.grad = None

    test_loss_again = custom_for_causal_lm_loss(logits, labels, vocab_size=V)
    test_loss_again.backward()
    torch.testing.assert_close(logits.grad, ref_grad)

    # 2. Reduction == "none"
    ref_none = F.cross_entropy(s_logits.view(-1, V), s_labels.view(-1), ignore_index=-100, reduction="none").view(B, S - 1)
    test_none = custom_for_causal_lm_loss(logits, labels, vocab_size=V, reduction="none")
    assert test_none.shape == (B, S - 1)
    torch.testing.assert_close(test_none, ref_none)

    # 3. Explicit shift_labels passed
    test_shift = custom_for_causal_lm_loss(logits, labels, vocab_size=V, shift_labels=s_labels)
    torch.testing.assert_close(test_shift, ref_loss)

    # 4. Reduction == "sum" with num_items_in_batch
    ref_sum = F.cross_entropy(s_logits.view(-1, V), s_labels.view(-1), ignore_index=-100, reduction="sum") / 5
    test_sum = custom_for_causal_lm_loss(logits, labels, vocab_size=V, reduction="sum", num_items_in_batch=5)
    torch.testing.assert_close(test_sum, ref_sum)

    if torch.cuda.is_available():
        logits_cuda = torch.randn(B, S, V, device="cuda", dtype=torch.float16, requires_grad=True)
        labels_cuda = torch.randint(0, V, (B, S), device="cuda")
        labels_cuda[0, 2] = -100

        s_logits_cuda = logits_cuda.float()[..., :-1, :].contiguous()
        s_labels_cuda = labels_cuda[..., 1:].contiguous()
        ref_cuda = F.cross_entropy(s_logits_cuda.view(-1, V), s_labels_cuda.view(-1), ignore_index=-100)

        test_cuda = custom_for_causal_lm_loss(logits_cuda, labels_cuda, vocab_size=V)
        torch.testing.assert_close(test_cuda.float(), ref_cuda, rtol=2e-3, atol=2e-3)


def test_pad_token_pruning_and_mlp():
    from solution.swiglu import set_current_valid_indices, clear_current_valid_indices

    torch.manual_seed(42)
    B, S, D = 2, 4, 16
    x = torch.randn(B, S, D, requires_grad=True)

    # Simulate right-padded mask: seq 0 has 2 tokens, seq 1 has 3 tokens
    # Token indices in flattened [B*S]: [0, 1] for row 0, [4, 5, 6] for row 1
    valid_indices = torch.tensor([0, 1, 4, 5, 6], dtype=torch.long)
    total_tokens = B * S

    set_current_valid_indices(valid_indices, total_tokens)
    try:
        from solution.swiglu import _CURRENT_VALID_INDICES, _CURRENT_TOTAL_TOKENS
        assert _CURRENT_VALID_INDICES is not None
        assert _CURRENT_TOTAL_TOKENS == total_tokens

        # Verify index_select and index_copy_ forward and backward math
        x_flat = x.reshape(-1, D)
        x_valid = x_flat.index_select(0, valid_indices)
        out_valid = x_valid * 2.0  # mock linear projection
        out_flat = out_valid.new_zeros((total_tokens, D))
        out_flat.index_copy_(0, valid_indices, out_valid)
        res = out_flat.view(B, S, D)

        loss = res.sum()
        loss.backward()
        assert x.grad is not None
        x_grad_flat = x.grad.reshape(-1, D)
        invalid_mask = torch.ones(total_tokens, dtype=torch.bool)
        invalid_mask[valid_indices] = False
        assert (x_grad_flat[invalid_mask] == 0.0).all()
        assert (x_grad_flat[valid_indices] == 2.0).all()
    finally:
        clear_current_valid_indices()

    from solution.swiglu import _CURRENT_VALID_INDICES
    assert _CURRENT_VALID_INDICES is None

    # 2. Test case where max_len == orig_S (row 0 has 16 tokens, rows 1, 2, 3 have length 4)
    # Verifies that when collator pads to longest sequence (max_len == orig_S),
    # unpadding logic still activates and processes only valid tokens (28 out of 64).
    B_batch, orig_S = 4, 16
    attention_mask = torch.zeros(B_batch, orig_S, dtype=torch.long)
    attention_mask[0, :] = 1   # Row 0: 16 valid tokens (max_len == orig_S)
    attention_mask[1, :4] = 1  # Row 1: 4 valid tokens
    attention_mask[2, :4] = 1  # Row 2: 4 valid tokens
    attention_mask[3, :4] = 1  # Row 3: 4 valid tokens

    # Pruning stats transfer check (identical to solution/patch.py)
    seq_lens = attention_mask.sum(dim=-1)
    max_len_t = seq_lens.max()
    sum_len_t = seq_lens.sum()
    is_right_t = (attention_mask[:, :-1] >= attention_mask[:, 1:]).all().to(seq_lens.dtype)
    stats = torch.stack([max_len_t, sum_len_t, is_right_t]).cpu().tolist()
    max_len, n_valid, is_right_padded = int(stats[0]), int(stats[1]), bool(stats[2])

    assert max_len == orig_S == 16, f"Expected max_len == orig_S == 16, got {max_len}"
    assert n_valid == 28, f"Expected n_valid == 28, got {n_valid}"
    assert is_right_padded is True

    # Must NOT fallback to orig_model_forward when max_len == orig_S
    should_fallback = (not is_right_padded or max_len <= 0 or max_len > orig_S)
    assert not should_fallback, "Must not fallback to orig_model_forward when max_len == orig_S!"

    total_tokens_batch = B_batch * max_len  # 64
    has_valid_indices = (0 < n_valid <= int(0.85 * total_tokens_batch))
    assert has_valid_indices is True, "has_valid_indices must activate for 28/64 tokens"

    valid_mask = (attention_mask.reshape(-1) != 0)
    batch_valid_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    assert batch_valid_indices.numel() == 28

    set_current_valid_indices(batch_valid_indices, total_tokens_batch)
    try:
        from solution.swiglu import _CURRENT_VALID_INDICES, _CURRENT_TOTAL_TOKENS, swiglu
        assert _CURRENT_VALID_INDICES is not None
        assert _CURRENT_VALID_INDICES.numel() == 28
        assert _CURRENT_TOTAL_TOKENS == total_tokens_batch == 64

        # Mock Qwen2MLP to track exactly how many tokens are processed
        class MockQwen2MLP:
            def __init__(self):
                self.tokens_processed_gate = 0
                self.tokens_processed_up = 0
                self.tokens_processed_down = 0

            def gate_proj(self, x):
                self.tokens_processed_gate += x.shape[0]
                return x

            def up_proj(self, x):
                self.tokens_processed_up += x.shape[0]
                return x

            def down_proj(self, x):
                self.tokens_processed_down += x.shape[0]
                return x * 3.0

        mock_mlp = MockQwen2MLP()
        x_batch = torch.randn(B_batch, orig_S, D, requires_grad=True)

        # Unpadded MLP forward logic matching patch_qwen2_mlp
        x_flat = x_batch.view(-1, D) if x_batch.is_contiguous() else x_batch.reshape(-1, D)
        indices = _CURRENT_VALID_INDICES if _CURRENT_VALID_INDICES.device == x_batch.device else _CURRENT_VALID_INDICES.to(x_batch.device)
        x_valid = x_flat.index_select(0, indices)

        # Verify only 28 tokens are processed by MLP layers, NOT 64
        assert x_valid.shape[0] == 28, f"Expected 28 tokens processed, got {x_valid.shape[0]}"
        out_valid = mock_mlp.down_proj(swiglu(mock_mlp.gate_proj(x_valid), mock_mlp.up_proj(x_valid)))
        assert mock_mlp.tokens_processed_gate == 28
        assert mock_mlp.tokens_processed_up == 28
        assert mock_mlp.tokens_processed_down == 28

        out_flat = out_valid.new_zeros((_CURRENT_TOTAL_TOKENS, D))
        out_flat.index_copy_(0, indices, out_valid)
        out_batch = out_flat.view(x_batch.shape)
        assert out_batch.shape == (B_batch, orig_S, D)

        # Verify backward gradients: valid tokens receive non-zero grad, padded tokens receive 0.0
        loss = out_batch.sum()
        loss.backward()
        assert x_batch.grad is not None
        x_grad_flat = x_batch.grad.reshape(-1, D)
        invalid_mask = torch.ones(total_tokens_batch, dtype=torch.bool)
        invalid_mask[batch_valid_indices] = False
        assert (x_grad_flat[invalid_mask] == 0.0).all()
        assert (x_grad_flat[batch_valid_indices] != 0.0).all()
    finally:
        clear_current_valid_indices()

    from solution.swiglu import _CURRENT_VALID_INDICES
    assert _CURRENT_VALID_INDICES is None

    # Edge cases: Left-padded and mixed padding must NOT pass is_right_padded check
    mask_left = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]], dtype=torch.long)
    assert not bool((mask_left[:, :-1] >= mask_left[:, 1:]).all().item())

    mask_mixed = torch.tensor([[1, 0, 1, 0], [1, 1, 1, 1]], dtype=torch.long)
    assert not bool((mask_mixed[:, :-1] >= mask_mixed[:, 1:]).all().item())

    # 3. Direct end-to-end test of patch_qwen2_model and patched_model_forward
    import types
    from solution.patch import patch_qwen2_model

    # Setup mock transformers.models.qwen2.modeling_qwen2 if needed
    try:
        import transformers.models.qwen2.modeling_qwen2 as modeling_qwen2
    except Exception:
        import sys
        if "transformers" not in sys.modules:
            sys.modules["transformers"] = types.ModuleType("transformers")
        if "transformers.models" not in sys.modules:
            sys.modules["transformers.models"] = types.ModuleType("transformers.models")
        if "transformers.models.qwen2" not in sys.modules:
            sys.modules["transformers.models.qwen2"] = types.ModuleType("transformers.models.qwen2")
        modeling_qwen2 = types.ModuleType("transformers.models.qwen2.modeling_qwen2")
        class DummyQwen2Model:
            def forward(self, *args, **kwargs):
                pass
        modeling_qwen2.Qwen2Model = DummyQwen2Model
        sys.modules["transformers.models.qwen2.modeling_qwen2"] = modeling_qwen2

    saved_orig_forward = getattr(modeling_qwen2.Qwen2Model, "forward", None)
    forward_calls = []
    def orig_forward(self, input_ids=None, attention_mask=None, position_ids=None, **kwargs):
        from solution.swiglu import _CURRENT_VALID_INDICES
        forward_calls.append({
            "input_ids_shape": tuple(input_ids.shape) if input_ids is not None else None,
            "attention_mask": attention_mask,
            "has_valid_indices": _CURRENT_VALID_INDICES is not None,
            "num_valid_indices": _CURRENT_VALID_INDICES.numel() if _CURRENT_VALID_INDICES is not None else 0,
        })
        B_in, S_in = input_ids.shape
        return torch.randn(B_in, S_in, D, device=input_ids.device)

    try:
        modeling_qwen2.Qwen2Model.forward = orig_forward
        patch_qwen2_model()

        mock_model = object.__new__(modeling_qwen2.Qwen2Model)
        mock_model.training = True

        class MockCudaTensor(torch.Tensor):
            @property
            def is_cuda(self):
                return True

        def to_device(t):
            if torch.cuda.is_available():
                return t.cuda()
            return t.as_subclass(MockCudaTensor)

        # Test A: max_len == orig_S (16 == 16) with 28 valid tokens
        input_ids_test = to_device(torch.randint(0, 100, (4, 16)))
        attention_mask = to_device(attention_mask)
        out_a = modeling_qwen2.Qwen2Model.forward(mock_model, input_ids=input_ids_test, attention_mask=attention_mask)
        assert out_a.shape == (4, 16, D)
        assert len(forward_calls) == 1
        call_a = forward_calls[-1]
        assert call_a["input_ids_shape"] == (4, 16)
        assert call_a["attention_mask"] is None, "attention_mask must be None to trigger causal SDPA!"
        assert call_a["has_valid_indices"] is True
        assert call_a["num_valid_indices"] == 28

        from solution.swiglu import _CURRENT_VALID_INDICES
        assert _CURRENT_VALID_INDICES is None, "_CURRENT_VALID_INDICES must be cleared after forward!"

        # Test B: max_len < orig_S (e.g. max_len = 8, orig_S = 16)
        mask_short = torch.zeros(4, 16, dtype=torch.long)
        mask_short[0, :8] = 1
        mask_short[1, :4] = 1
        mask_short[2, :4] = 1
        mask_short[3, :2] = 1
        mask_short = to_device(mask_short)
        out_b = modeling_qwen2.Qwen2Model.forward(mock_model, input_ids=input_ids_test, attention_mask=mask_short)
        assert out_b.shape == (4, 16, D), "Output must be padded back to orig_S = 16!"
        call_b = forward_calls[-1]
        assert call_b["input_ids_shape"] == (4, 8), "input_ids must be pruned to max_len = 8!"
        assert call_b["attention_mask"] is None
        assert call_b["has_valid_indices"] is True
        assert call_b["num_valid_indices"] == 18

        # Test C: Left-padded fallback
        mask_left_batch = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]], dtype=torch.long)
        ids_left = torch.randint(0, 100, (2, 4))
        mask_left_batch = to_device(mask_left_batch)
        ids_left = to_device(ids_left)
        out_c = modeling_qwen2.Qwen2Model.forward(mock_model, input_ids=ids_left, attention_mask=mask_left_batch)
        assert out_c.shape == (2, 4, D)
        call_c = forward_calls[-1]
        assert call_c["attention_mask"] is not None, "Fallback must pass original attention_mask!"
        assert call_c["has_valid_indices"] is False
    finally:
        if saved_orig_forward is not None:
            modeling_qwen2.Qwen2Model.forward = saved_orig_forward
            patch_qwen2_model()
        elif hasattr(modeling_qwen2.Qwen2Model, "forward"):
            delattr(modeling_qwen2.Qwen2Model, "forward")


def test_for_causal_lm_loss_patch_and_loss_mapping():
    import sys
    import types
    from solution.cross_entropy import patch_qwen2_loss, FastCausalLossWrapper, custom_for_causal_lm_loss

    # Ensure transformers.loss.loss_utils exists (mock if running in minimal test env)
    try:
        import transformers.loss.loss_utils as loss_utils
    except Exception:
        if "transformers" not in sys.modules:
            sys.modules["transformers"] = types.ModuleType("transformers")
        if "transformers.loss" not in sys.modules:
            tl = types.ModuleType("transformers.loss")
            sys.modules["transformers.loss"] = tl
            sys.modules["transformers"].loss = tl
        loss_utils = types.ModuleType("transformers.loss.loss_utils")
        loss_utils.ForCausalLMLoss = lambda *a, **k: None
        loss_utils.LOSS_MAPPING = {}
        sys.modules["transformers.loss.loss_utils"] = loss_utils
        sys.modules["transformers.loss"].loss_utils = loss_utils

    patch_qwen2_loss()

    torch.manual_seed(42)
    B, S, V = 2, 8, 32
    logits = torch.randn(B, S, V, requires_grad=True)
    labels = torch.randint(0, V, (B, S))
    labels[0, 2] = -100

    # 1. Test loss_utils.ForCausalLMLoss with positional and keyword arguments
    loss_fn = loss_utils.ForCausalLMLoss
    l1 = loss_fn(logits=logits, labels=labels, vocab_size=V)
    assert isinstance(l1, torch.Tensor)
    assert l1.ndim == 0

    l1_pos = loss_fn(logits, labels, V)
    torch.testing.assert_close(l1, l1_pos)

    # 2. Test loss_utils.LOSS_MAPPING["ForCausalLM"] with keyword arguments
    assert "ForCausalLM" in loss_utils.LOSS_MAPPING
    mapping_fn = loss_utils.LOSS_MAPPING["ForCausalLM"]
    l2 = mapping_fn(logits=logits, labels=labels, vocab_size=V)
    assert isinstance(l2, torch.Tensor)
    torch.testing.assert_close(l1, l2)

    # 3. Test backward pass through patched loss
    l1.backward()
    assert logits.grad is not None
    assert not torch.isnan(logits.grad).any()

    # 4. Test with pre-shifted labels [B, S-1] and num_items_in_batch
    logits_shifted = torch.randn(B, S, V, requires_grad=True)
    labels_shifted = torch.randint(0, V, (B, S - 1))
    l_pre_shifted = loss_fn(logits=logits_shifted, labels=labels_shifted, vocab_size=V, num_items_in_batch=10)
    assert isinstance(l_pre_shifted, torch.Tensor)
    l_pre_shifted.backward()
    assert logits_shifted.grad is not None

    # 5. Test FastCausalLossWrapper both as direct function call and instantiated object
    l_wrap_func = FastCausalLossWrapper(logits=logits, labels=labels, vocab_size=V)
    torch.testing.assert_close(l1, l_wrap_func)

    wrapper_inst = FastCausalLossWrapper(orig_loss_fn=None)
    l_wrap_inst = wrapper_inst(logits=logits, labels=labels, vocab_size=V)
    torch.testing.assert_close(l1, l_wrap_inst)
    l_wrap_fwd = wrapper_inst.forward(logits=logits, labels=labels, vocab_size=V)
    torch.testing.assert_close(l1, l_wrap_fwd)

    # 6. Test CUDA if available
    if torch.cuda.is_available():
        logits_cuda = torch.randn(B, S, V, device="cuda", requires_grad=True)
        labels_cuda = torch.randint(0, V, (B, S), device="cuda")
        l_cuda = loss_utils.ForCausalLMLoss(logits=logits_cuda, labels=labels_cuda, vocab_size=V)
        assert isinstance(l_cuda, torch.Tensor)
        l_cuda.backward()
        assert logits_cuda.grad is not None
        assert not torch.isnan(logits_cuda.grad).any()


def test_single_pass_cached_outputs_and_fast_entropy():
    """Verify single-pass attachment of _cached_losses, _cached_entropy, and _cached_correct."""
    from solution.cross_entropy import custom_for_causal_lm_loss, fast_entropy_from_logits

    torch.manual_seed(42)
    B, S, V = 2, 8, 32
    logits = torch.randn(B, S, V, requires_grad=True)
    labels = torch.randint(0, V, (B, S))
    labels[0, 3] = -100

    loss = custom_for_causal_lm_loss(logits, labels, vocab_size=V)
    assert loss.ndim == 0

    # 1. Verify cached tensors are attached to logits
    assert hasattr(logits, "_cached_losses"), "logits must have _cached_losses"
    assert hasattr(logits, "_cached_entropy"), "logits must have _cached_entropy"
    assert hasattr(logits, "_cached_correct"), "logits must have _cached_correct"

    assert logits._cached_losses.shape == (B, S)
    assert logits._cached_entropy.shape == (B, S)
    assert logits._cached_correct.shape == (B, S)

    # 2. Verify fast_entropy_from_logits hits cache
    ent = fast_entropy_from_logits(logits)
    assert ent is logits._cached_entropy

    # 3. Verify entropy matches reference Shannon entropy
    with torch.no_grad():
        f_logits = logits.float()
        lse = torch.logsumexp(f_logits, dim=-1)
        probs = torch.softmax(f_logits, dim=-1)
        ref_entropy = lse - torch.sum(probs * f_logits, dim=-1)
    torch.testing.assert_close(logits._cached_entropy, ref_entropy, rtol=1e-4, atol=1e-4)

    # 4. Verify top-1 correctness matches reference for valid tokens
    with torch.no_grad():
        preds = logits.argmax(dim=-1)
        shift_labels = labels[:, 1:]
        shift_preds = preds[:, :-1]
        valid_mask = (shift_labels != -100) & (shift_labels >= 0) & (shift_labels < V)
        ref_correct = (shift_preds == shift_labels).float() * valid_mask.float()
        test_correct = logits._cached_correct[:, :-1] * valid_mask.float()
    torch.testing.assert_close(test_correct, ref_correct)


def test_zero_copy_sft_trainer_and_rewind():
    """Verify patched SFTTrainer.compute_loss and rewind_hf.row_losses utilize cache without contiguous slice."""
    import sys
    import types
    from solution.cross_entropy import patch_qwen2_loss, custom_for_causal_lm_loss

    # Track modules added to sys.modules for cleanup
    added_modules = []
    try:
        # Setup mock trl and soup_cli modules if not present
        if "trl" not in sys.modules:
            sys.modules["trl"] = types.ModuleType("trl")
            added_modules.append("trl")
        if "trl.trainer" not in sys.modules:
            sys.modules["trl.trainer"] = types.ModuleType("trl.trainer")
            added_modules.append("trl.trainer")
        if "trl.trainer.sft_trainer" not in sys.modules:
            sft_mod = types.ModuleType("trl.trainer.sft_trainer")
            class MockBaseTrainer:
                def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                    outputs = model(**inputs)
                    loss = outputs["loss"] if isinstance(outputs, dict) else outputs.loss
                    return (loss, outputs) if return_outputs else loss

            class MockSFTTrainer(MockBaseTrainer):
                pass

            sft_mod.SFTTrainer = MockSFTTrainer
            sys.modules["trl.trainer.sft_trainer"] = sft_mod
            sys.modules["trl.trainer"].sft_trainer = sft_mod
            added_modules.append("trl.trainer.sft_trainer")

        if "soup_cli" not in sys.modules:
            sys.modules["soup_cli"] = types.ModuleType("soup_cli")
            added_modules.append("soup_cli")
        if "soup_cli.trainer" not in sys.modules:
            sys.modules["soup_cli.trainer"] = types.ModuleType("soup_cli.trainer")
            added_modules.append("soup_cli.trainer")
        if "soup_cli.trainer.rewind_hf" not in sys.modules:
            rewind_mod = types.ModuleType("soup_cli.trainer.rewind_hf")
            def mock_orig_row_losses(logits, labels):
                return [1.0] * labels.shape[0], [labels.shape[1] - 1] * labels.shape[0]
            def mock_from_token_losses(token_losses, labels):
                if token_losses.ndim == 1:
                    token_losses = token_losses.view(labels.shape[0], -1)
                return token_losses.mean(dim=-1).tolist(), [labels.shape[1] - 1] * labels.shape[0]
            rewind_mod.row_losses = mock_orig_row_losses
            rewind_mod.row_losses_from_token_losses = mock_from_token_losses
            sys.modules["soup_cli.trainer.rewind_hf"] = rewind_mod
            sys.modules["soup_cli.trainer"].rewind_hf = rewind_mod
            added_modules.append("soup_cli.trainer.rewind_hf")

        patch_qwen2_loss()

        # 1. Test fast_sft_compute_loss with super().compute_loss delegation
        sft_mod = sys.modules["trl.trainer.sft_trainer"]
        trainer = object.__new__(sft_mod.SFTTrainer)
        trainer.label_smoother = None
        trainer.compute_loss_func = None
        trainer.model_accepts_loss_kwargs = False
        trainer._metrics = {"train": {}}
        trainer.model = types.SimpleNamespace(training=True)
        trainer.accelerator = None

        B, S, V = 2, 8, 32
        logits = torch.randn(B, S, V, requires_grad=True)
        labels = torch.randint(0, V, (B, S))
        labels[0, 2] = -100

        # Run custom_for_causal_lm_loss to attach cache to logits
        loss_val = custom_for_causal_lm_loss(logits, labels, vocab_size=V)

        class MockOutput:
            def __init__(self, loss, logits):
                self.loss = loss
                self.logits = logits

        class MockModel:
            def __call__(self, **kwargs):
                return MockOutput(loss_val, logits)

        inputs = {"labels": labels, "attention_mask": torch.ones(B, S)}
        loss_out, outputs_out = sft_mod.SFTTrainer.compute_loss(trainer, MockModel(), inputs, return_outputs=True)
        assert loss_out is loss_val
        assert outputs_out.logits is logits
        assert len(trainer._metrics["train"]["entropy"]) == 1
        assert len(trainer._metrics["train"]["mean_token_accuracy"]) == 1
        assert 0.0 <= trainer._metrics["train"]["mean_token_accuracy"][0] <= 1.0

        # Also test with return_outputs=False
        loss_only = sft_mod.SFTTrainer.compute_loss(trainer, MockModel(), inputs, return_outputs=False)
        assert loss_only is loss_val

        # 2. Test fast_row_losses with cached token losses returns 2-tuple (row_loss, row_tokens)
        rewind_mod = sys.modules["soup_cli.trainer.rewind_hf"]
        row_loss, row_tokens = rewind_mod.row_losses(logits, labels)
        assert isinstance(row_loss, list)
        assert isinstance(row_tokens, list)
        assert len(row_loss) == B
        assert len(row_tokens) == B

        # 3. Test FastCausalLossWrapper instantiation and direct call
        from solution.cross_entropy import FastCausalLossWrapper
        wrapper = FastCausalLossWrapper()
        loss_w = wrapper(logits, labels, vocab_size=V)
        assert loss_w is not None
    finally:
        for mod_name in reversed(added_modules):
            sys.modules.pop(mod_name, None)


def test_ce_cache_backup_and_view_wrapper():
    """Verify _LAST_CE_CACHE works even when logits is wrapped in a new Tensor object via .view()."""
    from solution.cross_entropy import custom_for_causal_lm_loss, _get_ce_cache, fast_entropy_from_logits

    B, S, V = 2, 4, 16
    logits = torch.randn(B, S, V, requires_grad=True)
    labels = torch.randint(0, V, (B, S))

    # Compute loss, which caches into logits and _LAST_CE_CACHE
    custom_for_causal_lm_loss(logits, labels, vocab_size=V)

    # Creating a view creates a new Tensor Python wrapper without dynamic attributes
    logits_view = logits.view(B, S, V)
    assert not hasattr(logits_view, "_cached_losses")
    assert not hasattr(logits_view, "_cached_entropy")
    assert not hasattr(logits_view, "_cached_correct")

    # _get_ce_cache should recover them via _LAST_CE_CACHE using data_ptr
    c_losses, c_entropy, c_correct = _get_ce_cache(logits_view)
    assert c_losses is not None and c_losses.shape == (B, S)
    assert c_entropy is not None and c_entropy.shape == (B, S)
    assert c_correct is not None and c_correct.shape == (B, S)

    # fast_entropy_from_logits should also work via _LAST_CE_CACHE
    ent = fast_entropy_from_logits(logits_view)
    assert ent.shape == (B, S)
    torch.testing.assert_close(ent, c_entropy)





