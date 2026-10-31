"""
Fused Cross-Entropy forward & backward in Triton.
Replaces PyTorch cross-entropy and HuggingFace ForCausalLMLoss / fixed_cross_entropy in Qwen2 training.
"""
import torch
import triton
import triton.language as tl

# =====================================================================
# Оптимальные параметры, найденные через автотюнинг на Kaggle T4:
# FWD: BLOCK_SIZE: 4096, num_warps: 8, num_stages: 2
# BWD: BLOCK_SIZE: 4096, num_warps: 8, num_stages: 2
# =====================================================================
BLOCK_SIZE_FWD = 4096
NUM_WARPS_FWD = 8
NUM_STAGES_FWD = 2

BLOCK_SIZE_BWD = 4096
NUM_WARPS_BWD = 8
NUM_STAGES_BWD = 2


# =====================================================================
# 1. FORWARD KERNEL (Stream over Vocabulary columns in SRAM)
# =====================================================================
@triton.jit
def _cross_entropy_fwd_kernel(
    logits_ptr,      # [N, V] — логиты
    targets_ptr,     # [N] — целевые индексы токенов
    loss_ptr,        # [N] — выходной вектор потерь
    lse_ptr,         # [N] — сохраненные LSE для Backward
    stride_logits_n, # Смещение по строкам
    V,               # Размер словаря (152064)
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    logits_ptr += row_idx * stride_logits_n
    target_idx = tl.load(targets_ptr + row_idx).to(tl.int64)

    # Игнорируемые токены (например, padding index -100)
    valid = (target_idx >= 0) & (target_idx < V)
    if not valid:
        tl.store(loss_ptr + row_idx, 0.0)
        tl.store(lse_ptr + row_idx, 0.0)
    else:
        # Прямая загрузка логита правильного токена z_{i, y_i}
        z_target = tl.load(logits_ptr + target_idx).to(tl.float32)

        # Аккумуляторы для Online LogSumExp в fp32
        m_row = -float('inf')
        d_row = 0.0

        # Стриминг по колонкам словаря блоками BLOCK_SIZE
        for col_off in range(0, V, BLOCK_SIZE):
            cols = col_off + tl.arange(0, BLOCK_SIZE)
            mask = cols < V

            # Загружаем блок логитов в fp32
            z_chunk = tl.load(logits_ptr + cols, mask=mask, other=-float('inf')).to(tl.float32)

            # 1. Находим локальный максимум блока с учетом маски
            m_chunk = tl.max(tl.where(mask, z_chunk, -float('inf')), axis=0)
            m_new = tl.maximum(m_row, m_chunk)

            # 2. Пересчитываем экспоненциальную сумму (Online Rescaling)
            scale = tl.where(m_row == -float('inf'), 0.0, tl.exp(m_row - m_new))
            d_row = d_row * scale + tl.sum(tl.where(mask, tl.exp(z_chunk - m_new), 0.0), axis=0)
            m_row = m_new

        # Итоговый LogSumExp и Loss
        lse_i = m_row + tl.log(d_row)
        loss_i = tl.maximum(0.0, lse_i - z_target)

        tl.store(lse_ptr + row_idx, lse_i)
        tl.store(loss_ptr + row_idx, loss_i)


# =====================================================================
# 2. BACKWARD KERNEL
# =====================================================================
@triton.jit
def _cross_entropy_bwd_kernel(
    dloss_ptr,       # [N] — входящий градиент (обычно 1/N или dL)
    logits_ptr,      # [N, V]
    targets_ptr,     # [N]
    lse_ptr,         # [N]
    dlogits_ptr,     # [N, V] — вычисляемый dL/dZ
    stride_logits_n,
    stride_dlogits_n,
    V,
    BLOCK_SIZE: tl.constexpr,
    INPLACE: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    logits_ptr += row_idx * stride_logits_n
    dlogits_ptr += row_idx * stride_dlogits_n
    target_idx = tl.load(targets_ptr + row_idx).to(tl.int64)
    dloss = tl.load(dloss_ptr + row_idx).to(tl.float32)
    valid = (target_idx >= 0) & (target_idx < V) & (dloss != 0.0)
    if not valid:
        if INPLACE:
            for col_off in range(0, V, BLOCK_SIZE):
                cols = col_off + tl.arange(0, BLOCK_SIZE)
                mask = cols < V
                zero = tl.zeros([BLOCK_SIZE], dtype=dlogits_ptr.dtype.element_ty)
                tl.store(dlogits_ptr + cols, zero, mask=mask)
        return


    lse_i = tl.load(lse_ptr + row_idx).to(tl.float32)

    # Стриминг по колонкам для вычисления (Softmax - OneHot) * dloss
    for col_off in range(0, V, BLOCK_SIZE):
        cols = col_off + tl.arange(0, BLOCK_SIZE)
        mask = cols < V
        z_chunk = tl.load(logits_ptr + cols, mask=mask, other=-float('inf')).to(tl.float32)

        # Softmax(z) = exp(z - LSE)
        prob = tl.exp(z_chunk - lse_i)

        # dZ = (Prob - 1(j == target)) * dloss
        is_target = cols == target_idx
        dZ = tl.where(is_target, prob - 1.0, prob) * dloss

        tl.store(dlogits_ptr + cols, dZ.to(dlogits_ptr.dtype.element_ty), mask=mask)


# Удобные атрибуты для совместимости
_cross_entropy_fwd_kernel.best_config = triton.Config({'BLOCK_SIZE': BLOCK_SIZE_FWD}, num_warps=NUM_WARPS_FWD, num_stages=NUM_STAGES_FWD)
_cross_entropy_bwd_kernel.best_config = triton.Config({'BLOCK_SIZE': BLOCK_SIZE_BWD}, num_warps=NUM_WARPS_BWD, num_stages=NUM_STAGES_BWD)


# =====================================================================
# 3. PYTORCH AUTOGRAD FUNCTION
# =====================================================================
class FusedCrossEntropyFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100):
        ctx.orig_logits_shape = logits.shape
        ctx.orig_targets_shape = targets.shape

        if not getattr(logits, "is_cuda", False) or not getattr(targets, "is_cuda", False):
            # CPU fallback via standard PyTorch
            shape_2d = logits.reshape(-1, logits.shape[-1])
            targets_1d = targets.reshape(-1)
            if targets_1d.device != shape_2d.device:
                targets_1d = targets_1d.to(shape_2d.device)
            loss = torch.nn.functional.cross_entropy(
                shape_2d.float(), targets_1d, ignore_index=ignore_index, reduction="none"
            )
            ctx.save_for_backward(logits, targets)
            ctx.is_cuda = False
            ctx.ignore_index = ignore_index
            return loss.view_as(targets)

        shape_2d = logits.reshape(-1, logits.shape[-1]).contiguous()
        targets_1d = targets.reshape(-1).contiguous()
        N, V = shape_2d.shape

        if N == 0:
            loss = torch.empty(targets.shape, device=logits.device, dtype=torch.float32)
            ctx.save_for_backward(shape_2d, targets_1d, torch.empty(0, device=logits.device, dtype=torch.float32))
            ctx.is_cuda = True
            ctx.ignore_index = ignore_index
            return loss

        loss = torch.empty(N, device=logits.device, dtype=torch.float32)
        lse = torch.empty(N, device=logits.device, dtype=torch.float32)

        _cross_entropy_fwd_kernel[(N,)](
            shape_2d,
            targets_1d,
            loss,
            lse,
            shape_2d.stride(0),
            V,
            BLOCK_SIZE=BLOCK_SIZE_FWD,
            num_warps=NUM_WARPS_FWD,
            num_stages=NUM_STAGES_FWD,
        )
        ctx.save_for_backward(shape_2d, targets_1d, lse)
        ctx.is_cuda = True
        ctx.ignore_index = ignore_index
        return loss.view_as(targets)

    @staticmethod
    def backward(ctx, dloss: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None

        if not getattr(ctx, "is_cuda", True):
            # CPU backward via autograd
            logits, targets = ctx.saved_tensors
            with torch.enable_grad():
                l_detach = logits.detach().requires_grad_(True)
                shape_2d = l_detach.reshape(-1, l_detach.shape[-1])
                targets_1d = targets.reshape(-1)
                if targets_1d.device != shape_2d.device:
                    targets_1d = targets_1d.to(shape_2d.device)
                loss = torch.nn.functional.cross_entropy(
                    shape_2d.float(), targets_1d, ignore_index=ctx.ignore_index, reduction="none"
                ).view_as(targets)
                dloss_in = dloss.to(loss.device).float()
                torch.autograd.backward(loss, dloss_in)
                dlogits = l_detach.grad.to(logits.dtype)
            return dlogits, None, None

        logits, targets, lse = ctx.saved_tensors
        dloss = dloss.contiguous()
        N, V = logits.shape
        if N == 0:
            return torch.empty(ctx.orig_logits_shape, dtype=logits.dtype, device=logits.device), None, None

        is_leaf = getattr(logits, "is_leaf", False)
        # In real training, logits is non-leaf (output of lm_head); compute in-place to save 622 MiB
        can_inplace = not is_leaf and logits.is_contiguous()

        if can_inplace:
            dlogits = logits
            inplace = True
        else:
            dlogits = torch.zeros_like(logits)
            inplace = False

        if dloss.numel() == 1:
            dloss_1d = dloss.expand(N).contiguous()
        else:
            dloss_1d = dloss.reshape(-1).contiguous()

        _cross_entropy_bwd_kernel[(N,)](
            dloss_1d,
            logits,
            targets,
            lse,
            dlogits,
            logits.stride(0),
            dlogits.stride(0),
            V,
            BLOCK_SIZE=BLOCK_SIZE_BWD,
            INPLACE=inplace,
            num_warps=NUM_WARPS_BWD,
            num_stages=NUM_STAGES_BWD,
        )
        return dlogits.view(ctx.orig_logits_shape), None, None


def fused_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
    return FusedCrossEntropyFunction.apply(logits, targets, ignore_index)


# =====================================================================
# 4. FOR-CAUSAL-LM LOSS (Eliminates float() upcast and contiguous shift slice)
# =====================================================================
def custom_for_causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor = None,
    vocab_size: int = None,
    num_items_in_batch=None,
    ignore_index: int = -100,
    shift_labels=None,
    **kwargs,
):
    """
    Drop-in replacement for transformers ForCausalLMLoss:
    1. Keeps logits in native fp16/bf16 (avoids 1,245 MiB logits.float() copy).
    2. Instead of logits[..., :-1, :].contiguous() (another 1,243 MiB copy + SliceBackward0),
       constructs 16 KB shift_labels [B, S] with last position set to ignore_index (-100),
       and passes zero-copy logits.view(-1, V) directly to Triton fused_cross_entropy.
    """
    if (
        not isinstance(logits, torch.Tensor)
        or (labels is None and shift_labels is None)
        or (labels is not None and not isinstance(labels, torch.Tensor))
        or (labels is not None and labels.is_floating_point())
        or logits.ndim not in (2, 3)
    ):
        # Fallback for non-tensor or unexpected inputs
        upcast_logits = logits.float() if isinstance(logits, torch.Tensor) else logits
        target_in = labels if labels is not None else shift_labels
        if isinstance(logits, torch.Tensor) and logits.ndim == 3 and isinstance(target_in, torch.Tensor) and target_in.ndim == 2:
            s_logits = upcast_logits[..., :-1, :].contiguous()
            s_labels = target_in[..., 1:].contiguous() if shift_labels is None else shift_labels
            return custom_fixed_cross_entropy(
                s_logits, s_labels, num_items_in_batch=num_items_in_batch, ignore_index=ignore_index, **kwargs
            )
        return custom_fixed_cross_entropy(
            upcast_logits, target_in, num_items_in_batch=num_items_in_batch, ignore_index=ignore_index, **kwargs
        )

    V = logits.shape[-1]
    if vocab_size is not None and vocab_size < V:
        logits = logits[..., :vocab_size]
        V = vocab_size

    target = shift_labels if shift_labels is not None else labels

    # 3D logits: [B, S, V]
    if logits.ndim == 3:
        B, S, _ = logits.shape
        if isinstance(target, torch.Tensor) and target.ndim == 2:
            if target.shape[1] == S:
                # target is unshifted [B, S]: shift by 1 and set last position to ignore_index
                shift_labels_target = torch.full_like(target, ignore_index)
                shift_labels_target[..., :-1] = target[..., 1:]
            elif target.shape[1] == S - 1:
                # target is already shifted [B, S-1]: pad last position to match S
                shift_labels_target = torch.nn.functional.pad(target, (0, 1), value=ignore_index)
            else:
                shift_labels_target = target
        elif isinstance(target, torch.Tensor):
            shift_labels_target = target
        else:
            shift_labels_target = torch.full((B, S), ignore_index, dtype=torch.long, device=logits.device)

        logits_2d = logits.view(-1, V) if logits.is_contiguous() else logits.reshape(-1, V)
        targets_1d = shift_labels_target.reshape(-1)
    elif logits.ndim == 2:
        logits_2d = logits
        targets_1d = target.reshape(-1) if target is not None else torch.full((logits.shape[0],), ignore_index, dtype=torch.long, device=logits.device)
    else:
        logits_2d = logits.reshape(-1, V)
        targets_1d = target.reshape(-1) if target is not None else torch.full((logits_2d.shape[0],), ignore_index, dtype=torch.long, device=logits.device)

    reduction = kwargs.get("reduction", "sum" if num_items_in_batch is not None else "mean")
    losses = fused_cross_entropy(logits_2d, targets_1d, ignore_index=ignore_index)

    if reduction == "sum":
        loss = losses.sum()
        if num_items_in_batch is not None:
            if torch.is_tensor(num_items_in_batch):
                num_items_in_batch = num_items_in_batch.to(loss.device).clamp(min=1)
            else:
                num_items_in_batch = max(1, num_items_in_batch)
            loss = loss / num_items_in_batch
        return loss
    elif reduction == "none":
        if logits.ndim == 3:
            return losses.view(logits.shape[0], logits.shape[1])[..., :-1]
        return losses.view(logits.shape[:-1])
    else:
        # reduction == "mean"
        valid_mask = (targets_1d != ignore_index)
        denom = valid_mask.sum().to(dtype=losses.dtype, device=losses.device).clamp(min=1.0)
        return losses.sum() / denom


class FastCausalLossWrapper:
    """Callable wrapper that delegates to custom_for_causal_lm_loss.
    Works whether called directly as FastCausalLossWrapper(logits, labels, ...)
    or instantiated as FastCausalLossWrapper(orig_loss_fn).
    """
    def __new__(cls, *args, **kwargs):
        # If called directly like a function with loss inputs:
        if (
            kwargs.get("logits") is not None
            or "labels" in kwargs
            or (args and isinstance(args[0], torch.Tensor))
            or len(args) > 1
        ):
            return custom_for_causal_lm_loss(*args, **kwargs)
        return super().__new__(cls)

    def __init__(self, orig_loss_fn=None, *args, **kwargs):
        self.orig_loss_fn = orig_loss_fn

    def __call__(self, *args, **kwargs):
        return custom_for_causal_lm_loss(*args, **kwargs)

    def forward(self, *args, **kwargs):
        return custom_for_causal_lm_loss(*args, **kwargs)


def custom_for_causal_lm_call(self, *args, **kwargs):
    return custom_for_causal_lm_loss(*args, **kwargs)




# =====================================================================
# 5. MONKEY-PATCH ДЛЯ CROSS-ENTROPY И FOR-CAUSAL-LM LOSS
# =====================================================================
def custom_fixed_cross_entropy(source, target, num_items_in_batch=None, ignore_index=-100, **kwargs):
    if (
        not isinstance(source, torch.Tensor)
        or not isinstance(target, torch.Tensor)
        or not getattr(source, "is_cuda", False)
        or not getattr(target, "is_cuda", False)
        or target.is_floating_point()
        or source.ndim not in (1, 2, 3)
    ):
        import transformers.loss.loss_utils as loss_utils
        orig_fixed_ce = getattr(loss_utils, "_orig_fixed_cross_entropy", None)
        if orig_fixed_ce is not None:
            res = orig_fixed_ce(source, target, num_items_in_batch=num_items_in_batch,
                                 ignore_index=ignore_index, **kwargs)
        else:
            up_src = source.float() if isinstance(source, torch.Tensor) else source
            up_tgt = target.to(source.device) if isinstance(target, torch.Tensor) and isinstance(source, torch.Tensor) else target
            res = torch.nn.functional.cross_entropy(
                up_src.view(-1, up_src.shape[-1]), up_tgt.view(-1), ignore_index=ignore_index,
                reduction=kwargs.get("reduction", "mean"),
            )
        reduction = kwargs.get("reduction", "sum" if num_items_in_batch is not None else "mean")
        if reduction == "mean" and isinstance(res, torch.Tensor) and torch.isnan(res).any():
            if (target.reshape(-1) != ignore_index).sum() == 0:
                return torch.nan_to_num(res, nan=0.0)
        return res

    reduction = kwargs.get("reduction", "sum" if num_items_in_batch is not None else "mean")
    losses = fused_cross_entropy(source, target, ignore_index=ignore_index)
    if reduction == "sum":
        loss = losses.sum()
        if num_items_in_batch is not None:
            if torch.is_tensor(num_items_in_batch):
                num_items_in_batch = num_items_in_batch.to(loss.device).clamp(min=1)
            else:
                num_items_in_batch = max(1, num_items_in_batch)
            loss = loss / num_items_in_batch
        return loss
    elif reduction == "none":
        return losses
    else:
        valid_mask = (target.reshape(-1) != ignore_index)
        denom = valid_mask.sum().to(dtype=losses.dtype, device=losses.device).clamp(min=1.0)
        return losses.sum() / denom


def patch_qwen2_loss():
    """Подменяет CrossEntropyLoss в PyTorch и Transformers на Triton Fused Cross-Entropy."""
    import torch.nn as nn
    import torch.nn.functional as F

    orig_ce_forward = nn.CrossEntropyLoss.forward
    orig_f_cross_entropy = F.cross_entropy

    def custom_ce_forward(self, input: torch.Tensor, target: torch.Tensor):
        if (
            not isinstance(input, torch.Tensor)
            or not isinstance(target, torch.Tensor)
            or not getattr(input, "is_cuda", False)
            or not getattr(target, "is_cuda", False)
            or target.is_floating_point()
            or self.weight is not None
            or getattr(self, "label_smoothing", 0.0) != 0.0
            or input.ndim not in (1, 2, 3)
        ):
            res = orig_ce_forward(self, input, target)
            if self.reduction == "mean" and isinstance(res, torch.Tensor) and torch.isnan(res).any():
                ignore_idx = getattr(self, "ignore_index", -100)
                if (target.reshape(-1) != ignore_idx).sum() == 0:
                    return torch.nan_to_num(res, nan=0.0)
            return res

        ignore_idx = getattr(self, "ignore_index", -100)
        losses = fused_cross_entropy(input, target, ignore_index=ignore_idx)

        if self.reduction == "mean":
            valid_mask = target.reshape(-1) != ignore_idx
            denom = valid_mask.sum().to(dtype=losses.dtype, device=losses.device).clamp(min=1.0)
            return losses.sum() / denom
        elif self.reduction == "sum":
            return losses.sum()
        return losses

    def custom_f_cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100,
                                reduce=None, reduction="mean", label_smoothing=0.0):
        if (
            not isinstance(input, torch.Tensor)
            or not isinstance(target, torch.Tensor)
            or not getattr(input, "is_cuda", False)
            or not getattr(target, "is_cuda", False)
            or target.is_floating_point()
            or weight is not None
            or label_smoothing != 0.0
            or input.ndim not in (1, 2, 3)
            or (reduction not in ("mean", "sum", "none") and reduction is not None)
        ):
            res = orig_f_cross_entropy(input, target, weight=weight, size_average=size_average,
                                       ignore_index=ignore_index, reduce=reduce,
                                       reduction=reduction, label_smoothing=label_smoothing)
            if reduction == "mean" and isinstance(res, torch.Tensor) and torch.isnan(res).any():
                if (target.reshape(-1) != ignore_index).sum() == 0:
                    return torch.nan_to_num(res, nan=0.0)
            return res

        losses = fused_cross_entropy(input, target, ignore_index=ignore_index)
        if reduction == "mean":
            valid_mask = target.reshape(-1) != ignore_index
            denom = valid_mask.sum().to(dtype=losses.dtype, device=losses.device).clamp(min=1.0)
            return losses.sum() / denom
        elif reduction == "sum":
            return losses.sum()
        return losses

    # 1. Patch torch.nn and torch.nn.functional
    nn.CrossEntropyLoss.forward = custom_ce_forward
    F.cross_entropy = custom_f_cross_entropy

    # 2. Patch transformers.loss.loss_utils (fixed_cross_entropy used by ForCausalLMLoss)
    try:
        import transformers.loss.loss_utils as loss_utils
        if hasattr(loss_utils, "fixed_cross_entropy"):
            if not hasattr(loss_utils, "_orig_fixed_cross_entropy"):
                loss_utils._orig_fixed_cross_entropy = loss_utils.fixed_cross_entropy
        loss_utils.fixed_cross_entropy = custom_fixed_cross_entropy
        if hasattr(loss_utils, "cross_entropy"):
            loss_utils.cross_entropy = custom_f_cross_entropy

        if hasattr(loss_utils, "ForCausalLMLoss"):
            orig_loss = loss_utils.ForCausalLMLoss
            if isinstance(orig_loss, type):
                orig_loss.__call__ = custom_for_causal_lm_call
                orig_loss.forward = custom_for_causal_lm_call
            loss_utils.ForCausalLMLoss = custom_for_causal_lm_loss

        if hasattr(loss_utils, "LOSS_MAPPING") and isinstance(loss_utils.LOSS_MAPPING, dict):
            loss_utils.LOSS_MAPPING["ForCausalLM"] = custom_for_causal_lm_loss
    except Exception:
        pass

    # 3. Patch transformers.loss top level if present
    try:
        import transformers.loss as t_loss
        if hasattr(t_loss, "ForCausalLMLoss"):
            orig_loss = t_loss.ForCausalLMLoss
            if isinstance(orig_loss, type):
                orig_loss.__call__ = custom_for_causal_lm_call
                orig_loss.forward = custom_for_causal_lm_call
            t_loss.ForCausalLMLoss = custom_for_causal_lm_loss
        if hasattr(t_loss, "LOSS_MAPPING") and isinstance(t_loss.LOSS_MAPPING, dict):
            t_loss.LOSS_MAPPING["ForCausalLM"] = custom_for_causal_lm_loss
    except Exception:
        pass

    # 4. Patch transformers.modeling_utils
    try:
        import transformers.modeling_utils as mod_utils
        if hasattr(mod_utils, "ALL_LOSS_FUNCTIONS") and isinstance(mod_utils.ALL_LOSS_FUNCTIONS, dict):
            mod_utils.ALL_LOSS_FUNCTIONS["ForCausalLM"] = custom_for_causal_lm_loss
    except Exception:
        pass

    # 5. Patch transformers top level if present
    try:
        import transformers
        if hasattr(transformers, "ForCausalLMLoss"):
            transformers.ForCausalLMLoss = custom_for_causal_lm_loss
    except Exception:
        pass

    # 6. Patch transformers.models.qwen2.modeling_qwen2
    try:
        import transformers.models.qwen2.modeling_qwen2 as qwen2
        if hasattr(qwen2, "CrossEntropyLoss"):
            qwen2.CrossEntropyLoss.forward = custom_ce_forward
        if hasattr(qwen2, "fixed_cross_entropy"):
            qwen2.fixed_cross_entropy = custom_fixed_cross_entropy
        if hasattr(qwen2, "cross_entropy"):
            qwen2.cross_entropy = custom_f_cross_entropy
        if hasattr(qwen2, "ForCausalLMLoss"):
            orig_loss = qwen2.ForCausalLMLoss
            if isinstance(orig_loss, type):
                orig_loss.__call__ = custom_for_causal_lm_call
                orig_loss.forward = custom_for_causal_lm_call
            qwen2.ForCausalLMLoss = custom_for_causal_lm_loss

        # Hook Qwen2ForCausalLM.forward to ensure self.loss_function uses custom_for_causal_lm_loss
        if hasattr(qwen2, "Qwen2ForCausalLM"):
            orig_qwen2_forward = qwen2.Qwen2ForCausalLM.forward

            def patched_qwen2_forward(self, *args, **kwargs):
                self._loss_function = custom_for_causal_lm_loss
                try:
                    self.loss_function = custom_for_causal_lm_loss
                except (AttributeError, TypeError):
                    pass
                return orig_qwen2_forward(self, *args, **kwargs)

            qwen2.Qwen2ForCausalLM.forward = patched_qwen2_forward
    except Exception:
        pass

    # 5. Patch trl.trainer.utils.entropy_from_logits and sft_trainer to prevent 2.5 GB spikes
    try:
        import trl.trainer.utils as trl_utils
        orig_entropy = getattr(trl_utils, "entropy_from_logits", None)
        if orig_entropy is not None:
            def fast_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
                if not getattr(logits, "is_cuda", False) or logits.numel() == 0:
                    return orig_entropy(logits)
                with torch.no_grad():
                    orig_shape = logits.shape[:-1]
                    V = logits.shape[-1]
                    flat = logits.reshape(-1, V)
                    N = flat.shape[0]
                    CHUNK = 64
                    out = torch.empty(N, device=logits.device, dtype=torch.float32)
                    for i in range(0, N, CHUNK):
                        chunk = flat[i : i + CHUNK].float()
                        pd = torch.nn.functional.softmax(chunk, dim=-1)
                        e = torch.logsumexp(chunk, dim=-1) - torch.sum(pd * chunk, dim=-1)
                        out[i : i + chunk.shape[0]] = e
                    return out.view(orig_shape)

            trl_utils.entropy_from_logits = fast_entropy_from_logits
            try:
                import trl.trainer.sft_trainer as sft_mod
                if hasattr(sft_mod, "entropy_from_logits"):
                    sft_mod.entropy_from_logits = fast_entropy_from_logits
            except Exception:
                pass
    except Exception:
        pass


