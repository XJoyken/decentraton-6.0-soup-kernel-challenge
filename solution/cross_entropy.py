"""
Fused Cross-Entropy forward & backward in Triton.
Replaces PyTorch cross-entropy and HuggingFace ForCausalLMLoss / fixed_cross_entropy in Qwen2 training.
"""
import torch
import torch.nn.functional as F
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
    entropy_ptr,     # [N] — сохраненная энтропия
    correct_ptr,     # [N] — сохраненная top-1 правильность
    stride_logits_n, # Смещение по строкам
    V,               # Размер словаря (152064)
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    logits_ptr += row_idx * stride_logits_n
    target_idx = tl.load(targets_ptr + row_idx).to(tl.int64)

    # Игнорируемые токены (например, padding index -100 или out-of-bounds)
    valid = (target_idx >= 0) & (target_idx < V)
    safe_target = tl.where(valid, target_idx, 0)
    z_target = tl.load(logits_ptr + safe_target).to(tl.float32)

    # Аккумуляторы для Online LogSumExp & Shannon Entropy в fp32
    m_row = -float('inf')
    d_row = 0.0
    s_row = 0.0

    # Стриминг по колонкам словаря блоками BLOCK_SIZE для ВСЕХ строк
    for col_off in range(0, V, BLOCK_SIZE):
        cols = col_off + tl.arange(0, BLOCK_SIZE)
        mask = cols < V

        # Загружаем блок логитов в fp32 (other=0.0 avoids NaN when computing z_chunk * exp_z on masked columns)
        z_chunk = tl.load(logits_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        # 1. Находим локальный максимум блока с учетом маски
        m_chunk = tl.max(tl.where(mask, z_chunk, -float('inf')), axis=0)
        m_new = tl.maximum(m_row, m_chunk)

        # 2. Пересчитываем экспоненциальную сумму и взвешенную сумму z * exp(z) (Online Rescaling)
        alpha = tl.where(m_row == -float('inf'), 0.0, tl.exp(m_row - m_new))
        exp_z = tl.where(mask, tl.exp(z_chunk - m_new), 0.0)
        d_row = d_row * alpha + tl.sum(exp_z, axis=0)
        s_row = s_row * alpha + tl.sum(tl.where(mask, z_chunk * exp_z, 0.0), axis=0)
        m_row = m_new

    # Итоговый LogSumExp, Loss, Entropy и Top-1 Correctness
    lse_i = m_row + tl.log(d_row)
    entropy_i = tl.maximum(0.0, tl.where(d_row > 0.0, lse_i - (s_row / d_row), 0.0))
    loss_i = tl.where(valid, tl.maximum(0.0, lse_i - z_target), 0.0)
    correct_i = tl.where(valid & (z_target >= m_row), 1.0, 0.0)

    tl.store(lse_ptr + row_idx, lse_i)
    tl.store(loss_ptr + row_idx, loss_i)
    tl.store(entropy_ptr + row_idx, entropy_i)
    tl.store(correct_ptr + row_idx, correct_i)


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
        global _LAST_CE_CACHE
        ctx.orig_logits_shape = logits.shape
        ctx.orig_targets_shape = targets.shape

        if not getattr(logits, "is_cuda", False) or not getattr(targets, "is_cuda", False):
            # CPU fallback via standard PyTorch
            shape_2d = logits.reshape(-1, logits.shape[-1])
            C = logits.shape[-1]
            targets_clean = torch.where(
                (targets >= 0) & (targets < C),
                targets,
                torch.full_like(targets, ignore_index),
            )
            targets_1d = targets_clean.reshape(-1)
            if targets_1d.device != shape_2d.device:
                targets_1d = targets_1d.to(shape_2d.device)
            loss = torch.nn.functional.cross_entropy(
                shape_2d.float(), targets_1d, ignore_index=ignore_index, reduction="none"
            )
            ctx.save_for_backward(logits, targets_clean)
            ctx.is_cuda = False
            ctx.ignore_index = ignore_index

            try:
                target_shape = logits.shape[:-1]
                c_loss = loss.detach().view(target_shape)
                with torch.no_grad():
                    lse = torch.logsumexp(shape_2d.float(), dim=-1)
                    probs = torch.softmax(shape_2d.float(), dim=-1)
                    c_entropy = (lse - torch.sum(probs * shape_2d.float(), dim=-1)).view(target_shape)
                    valid = (targets_1d != ignore_index)
                    c_correct = ((valid & (shape_2d.argmax(dim=-1) == targets_1d)).float()).view(target_shape)
                logits._cached_losses = c_loss
                logits._cached_entropy = c_entropy
                logits._cached_correct = c_correct
                _LAST_CE_CACHE = (
                    logits.data_ptr(),
                    tuple(target_shape),
                    c_loss,
                    c_entropy,
                    c_correct,
                )
            except Exception:
                pass

            return loss.view_as(targets)

        shape_2d = logits.reshape(-1, logits.shape[-1]).contiguous()
        targets_1d = targets.reshape(-1).contiguous()
        N, V = shape_2d.shape

        if N == 0:
            loss = torch.empty(targets.shape, device=logits.device, dtype=torch.float32)
            ctx.save_for_backward(shape_2d, targets_1d, torch.empty(0, device=logits.device, dtype=torch.float32))
            ctx.is_cuda = True
            ctx.ignore_index = ignore_index
            target_shape = logits.shape[:-1]
            logits._cached_losses = loss.detach().view(target_shape)
            logits._cached_entropy = torch.empty(target_shape, device=logits.device, dtype=torch.float32)
            logits._cached_correct = torch.empty(target_shape, device=logits.device, dtype=torch.float32)
            return loss

        loss = torch.empty(N, device=logits.device, dtype=torch.float32)
        lse = torch.empty(N, device=logits.device, dtype=torch.float32)
        entropy = torch.empty(N, device=logits.device, dtype=torch.float32)
        correct = torch.empty(N, device=logits.device, dtype=torch.float32)

        _cross_entropy_fwd_kernel[(N,)](
            shape_2d,
            targets_1d,
            loss,
            lse,
            entropy,
            correct,
            shape_2d.stride(0),
            V,
            BLOCK_SIZE=BLOCK_SIZE_FWD,
            num_warps=NUM_WARPS_FWD,
            num_stages=NUM_STAGES_FWD,
        )
        ctx.save_for_backward(shape_2d, targets_1d, lse)
        ctx.is_cuda = True
        ctx.ignore_index = ignore_index

        try:
            target_shape = logits.shape[:-1]
            c_loss = loss.detach().view(target_shape)
            c_entropy = entropy.detach().view(target_shape)
            c_correct = correct.detach().view(target_shape)
            logits._cached_losses = c_loss
            logits._cached_entropy = c_entropy
            logits._cached_correct = c_correct
            _LAST_CE_CACHE = (
                logits.data_ptr(),
                tuple(target_shape),
                c_loss,
                c_entropy,
                c_correct,
            )
        except Exception:
            pass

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
                C = shape_2d.shape[-1]
                targets_clean = torch.where(
                    (targets >= 0) & (targets < C),
                    targets,
                    torch.full_like(targets, ctx.ignore_index),
                )
                targets_1d = targets_clean.reshape(-1)
                if targets_1d.device != shape_2d.device:
                    targets_1d = targets_1d.to(shape_2d.device)
                loss = torch.nn.functional.cross_entropy(
                    shape_2d.float(), targets_1d, ignore_index=ctx.ignore_index, reduction="none"
                ).view_as(targets)
                dloss_in = dloss.to(loss.device).float()
                if dloss_in.shape != loss.shape:
                    dloss_in = dloss_in.view_as(loss)
                torch.autograd.backward(loss, dloss_in)
                dlogits = l_detach.grad.to(logits.dtype)
            return dlogits.view(ctx.orig_logits_shape), None, None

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
_LAST_CE_CACHE = None


def _get_ce_cache(logits: torch.Tensor):
    """Retrieve cached (losses, entropy, correct) from logits or module-level _LAST_CE_CACHE."""
    losses = getattr(logits, "_cached_losses", None)
    entropy = getattr(logits, "_cached_entropy", None)
    correct = getattr(logits, "_cached_correct", None)

    global _LAST_CE_CACHE
    if (losses is None or entropy is None or correct is None) and _LAST_CE_CACHE is not None:
        try:
            if isinstance(logits, torch.Tensor) and logits.data_ptr() == _LAST_CE_CACHE[0]:
                target_shape = tuple(logits.shape[:-1])
                cached_shape = _LAST_CE_CACHE[1]
                if target_shape == cached_shape:
                    if losses is None:
                        losses = _LAST_CE_CACHE[2]
                    if entropy is None:
                        entropy = _LAST_CE_CACHE[3]
                    if correct is None:
                        correct = _LAST_CE_CACHE[4]
                elif _LAST_CE_CACHE[2] is not None and logits.numel() // logits.shape[-1] == _LAST_CE_CACHE[2].numel():
                    if losses is None and _LAST_CE_CACHE[2] is not None:
                        losses = _LAST_CE_CACHE[2].reshape(target_shape)
                    if entropy is None and _LAST_CE_CACHE[3] is not None:
                        entropy = _LAST_CE_CACHE[3].reshape(target_shape)
                    if correct is None and _LAST_CE_CACHE[4] is not None:
                        correct = _LAST_CE_CACHE[4].reshape(target_shape)

                try:
                    if losses is not None and not hasattr(logits, "_cached_losses"):
                        logits._cached_losses = losses
                    if entropy is not None and not hasattr(logits, "_cached_entropy"):
                        logits._cached_entropy = entropy
                    if correct is not None and not hasattr(logits, "_cached_correct"):
                        logits._cached_correct = correct
                except Exception:
                    pass
        except Exception:
            pass

    return losses, entropy, correct


def custom_for_causal_lm_loss(
    logits: torch.Tensor = None,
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
    if logits is None and labels is None and shift_labels is None:
        return FastCausalLossWrapper()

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

    orig_logits = logits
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

    # Attach cached tensors directly to logits and orig_logits, and store in _LAST_CE_CACHE
    global _LAST_CE_CACHE
    try:
        losses_detached = getattr(logits_2d, "_cached_losses", None)
        if losses_detached is None:
            losses_detached = losses.detach()
        entropy_detached = getattr(logits_2d, "_cached_entropy", None)
        correct_detached = getattr(logits_2d, "_cached_correct", None)

        orig_shape = tuple(orig_logits.shape[:-1])
        losses_view = losses_detached.reshape(orig_shape) if losses_detached is not None else None
        entropy_view = entropy_detached.reshape(orig_shape) if entropy_detached is not None else None
        correct_view = correct_detached.reshape(orig_shape) if correct_detached is not None else None

        _LAST_CE_CACHE = (
            orig_logits.data_ptr(),
            orig_shape,
            losses_view,
            entropy_view,
            correct_view,
        )

        tensors_to_cache = [logits]
        if orig_logits is not None and orig_logits is not logits:
            tensors_to_cache.append(orig_logits)
        for t in tensors_to_cache:
            target_shape = t.shape[:-1]
            if losses_view is not None:
                t._cached_losses = losses_view.reshape(target_shape)
            if entropy_view is not None:
                t._cached_entropy = entropy_view.reshape(target_shape)
            if correct_view is not None:
                t._cached_correct = correct_view.reshape(target_shape)
    except Exception:
        pass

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
        valid_mask = (targets_1d >= 0) & (targets_1d < V) & (targets_1d != ignore_index)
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
            or "shift_labels" in kwargs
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
        up_src = source.float() if isinstance(source, torch.Tensor) else source
        up_tgt = target.to(source.device) if isinstance(target, torch.Tensor) and isinstance(source, torch.Tensor) else target
        if isinstance(up_src, torch.Tensor) and isinstance(up_tgt, torch.Tensor):
            C = up_src.shape[-1]
            up_tgt_clean = torch.where((up_tgt >= 0) & (up_tgt < C), up_tgt, torch.full_like(up_tgt, ignore_index))
        else:
            up_tgt_clean = up_tgt

        import transformers.loss.loss_utils as loss_utils
        orig_fixed_ce = getattr(loss_utils, "_orig_fixed_cross_entropy", None)
        if orig_fixed_ce is not None:
            res = orig_fixed_ce(source, up_tgt_clean, num_items_in_batch=num_items_in_batch,
                                 ignore_index=ignore_index, **kwargs)
        else:
            res = torch.nn.functional.cross_entropy(
                up_src.view(-1, up_src.shape[-1]), up_tgt_clean.view(-1), ignore_index=ignore_index,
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
        valid_mask = (target.reshape(-1) >= 0) & (target.reshape(-1) < source.shape[-1]) & (target.reshape(-1) != ignore_index)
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
            if isinstance(input, torch.Tensor) and isinstance(target, torch.Tensor) and not getattr(input, "is_cuda", False):
                C = input.shape[-1]
                target_clean = torch.where(
                    (target >= 0) & (target < C),
                    target,
                    torch.full_like(target, getattr(self, "ignore_index", -100)),
                )
            else:
                target_clean = target
            res = orig_ce_forward(self, input, target_clean)
            if self.reduction == "mean" and isinstance(res, torch.Tensor) and torch.isnan(res).any():
                ignore_idx = getattr(self, "ignore_index", -100)
                if (target.reshape(-1) != ignore_idx).sum() == 0:
                    return torch.nan_to_num(res, nan=0.0)
            return res

        ignore_idx = getattr(self, "ignore_index", -100)
        losses = fused_cross_entropy(input, target, ignore_index=ignore_idx)

        if self.reduction == "mean":
            valid_mask = (target.reshape(-1) >= 0) & (target.reshape(-1) < input.shape[-1]) & (target.reshape(-1) != ignore_idx)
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
            if isinstance(input, torch.Tensor) and isinstance(target, torch.Tensor) and not getattr(input, "is_cuda", False):
                C = input.shape[-1]
                target_clean = torch.where(
                    (target >= 0) & (target < C),
                    target,
                    torch.full_like(target, ignore_index),
                )
            else:
                target_clean = target
            res = orig_f_cross_entropy(input, target_clean, weight=weight, size_average=size_average,
                                       ignore_index=ignore_index, reduce=reduce,
                                       reduction=reduction, label_smoothing=label_smoothing)
            if reduction == "mean" and isinstance(res, torch.Tensor) and torch.isnan(res).any():
                if (target.reshape(-1) != ignore_index).sum() == 0:
                    return torch.nan_to_num(res, nan=0.0)
            return res

        losses = fused_cross_entropy(input, target, ignore_index=ignore_index)
        if reduction == "mean":
            valid_mask = (target.reshape(-1) >= 0) & (target.reshape(-1) < input.shape[-1]) & (target.reshape(-1) != ignore_index)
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
            orig_qwen2_forward = getattr(qwen2.Qwen2ForCausalLM.forward, "_orig", qwen2.Qwen2ForCausalLM.forward)

            def patched_qwen2_forward(self, *args, **kwargs):
                self._loss_function = custom_for_causal_lm_loss
                try:
                    self.loss_function = custom_for_causal_lm_loss
                except (AttributeError, TypeError):
                    pass

                return orig_qwen2_forward(self, *args, **kwargs)

            patched_qwen2_forward._orig = orig_qwen2_forward
            qwen2.Qwen2ForCausalLM.forward = patched_qwen2_forward
    except Exception:
        pass

    # 7. Patch trl.trainer.utils.entropy_from_logits and sft_trainer to prevent memory spikes
    try:
        import trl.trainer.utils as trl_utils
        orig_entropy = getattr(trl_utils, "entropy_from_logits", None)
        if orig_entropy is not None:
            trl_utils.entropy_from_logits = fast_entropy_from_logits
            try:
                import trl.trainer.sft_trainer as sft_mod
                if hasattr(sft_mod, "entropy_from_logits"):
                    sft_mod.entropy_from_logits = fast_entropy_from_logits
            except Exception:
                pass
    except Exception:
        pass

    # 8. Patch trl.trainer.sft_trainer.SFTTrainer.compute_loss for zero-copy metrics
    try:
        import trl.trainer.sft_trainer as sft_mod
        if hasattr(sft_mod, "SFTTrainer") and hasattr(sft_mod.SFTTrainer, "compute_loss"):
            orig_sft_compute_loss = getattr(sft_mod.SFTTrainer.compute_loss, "_orig", sft_mod.SFTTrainer.compute_loss)

            def fast_sft_compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                if hasattr(super(sft_mod.SFTTrainer, self), "compute_loss"):
                    try:
                        res = super(sft_mod.SFTTrainer, self).compute_loss(
                            model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
                        )
                    except TypeError:
                        res = super(sft_mod.SFTTrainer, self).compute_loss(
                            model, inputs, return_outputs=True
                        )
                    if isinstance(res, tuple) and len(res) == 2:
                        loss, outputs = res
                    else:
                        loss, outputs = res, None
                else:
                    outputs = model(**inputs)
                    loss = outputs["loss"] if isinstance(outputs, dict) else outputs.loss

                # Zero-copy metric logging for entropy and mean_token_accuracy without shift_logits.contiguous()
                if (
                    hasattr(self, "_metrics")
                    and isinstance(self._metrics, dict)
                    and outputs is not None
                ):
                    try:
                        logits = getattr(outputs, "logits", None)
                        if logits is None and isinstance(outputs, dict):
                            logits = outputs.get("logits")
                        if logits is not None:
                            mode = "train" if getattr(getattr(self, "model", None), "training", True) else "eval"
                            if mode not in self._metrics:
                                self._metrics[mode] = {}
                            if "entropy" not in self._metrics[mode]:
                                self._metrics[mode]["entropy"] = []
                            if "mean_token_accuracy" not in self._metrics[mode]:
                                self._metrics[mode]["mean_token_accuracy"] = []

                            _, cached_entropy, cached_correct = _get_ce_cache(logits)

                            # 1. Shannon Entropy
                            if cached_entropy is not None:
                                per_token_entropy = cached_entropy
                            else:
                                per_token_entropy = fast_entropy_from_logits(logits)

                            if "attention_mask" in inputs and inputs["attention_mask"] is not None:
                                att_mask = inputs["attention_mask"]
                                if att_mask.shape == per_token_entropy.shape:
                                    entropy_val = (per_token_entropy * att_mask).sum() / att_mask.sum().clamp(min=1)
                                else:
                                    entropy_val = per_token_entropy.mean()
                            elif "position_ids" in inputs and inputs["position_ids"] is not None:
                                entropy_val = per_token_entropy.mean()
                            else:
                                entropy_val = per_token_entropy.mean()

                            if hasattr(self, "accelerator") and self.accelerator is not None:
                                entropy_val = self.accelerator.gather_for_metrics(entropy_val).mean().item()
                            elif torch.is_tensor(entropy_val):
                                entropy_val = entropy_val.item()
                            self._metrics[mode]["entropy"].append(entropy_val)

                            # 2. Mean Token Accuracy
                            if "labels" in inputs and inputs["labels"] is not None:
                                labels_t = inputs["labels"]
                                if labels_t.ndim >= 2 and labels_t.shape[1] > 1:
                                    shift_labels = labels_t[..., 1:]
                                    mask = (shift_labels != -100)
                                    num_virt = getattr(self, "num_virtual_tokens", None)
                                    if (
                                        (num_virt is None or num_virt == 0)
                                        and cached_correct is not None
                                        and cached_correct.ndim >= 2
                                        and cached_correct.shape[1] >= shift_labels.shape[1]
                                    ):
                                        correct_preds = cached_correct[..., :shift_labels.shape[1]]
                                    else:
                                        shift_logits = logits[..., :-1, :]  # Strided view, no contiguous()!
                                        if num_virt is not None and num_virt > 0:
                                            shift_logits = shift_logits[:, num_virt:, :]
                                        preds = shift_logits.argmax(dim=-1)
                                        correct_preds = (preds == shift_labels).float()

                                    correct_masked = correct_preds * mask.float()
                                    if hasattr(self, "accelerator") and self.accelerator is not None:
                                        num_valid = self.accelerator.gather_for_metrics(mask.sum()).sum()
                                        num_correct = self.accelerator.gather_for_metrics(correct_masked.sum()).sum()
                                    else:
                                        num_valid = mask.sum()
                                        num_correct = correct_masked.sum()

                                    num_valid_val = num_valid.item() if hasattr(num_valid, "item") else num_valid
                                    acc = (num_correct / num_valid).item() if num_valid_val > 0 else 0.0
                                    self._metrics[mode]["mean_token_accuracy"].append(acc)
                    except Exception:
                        pass

                return (loss, outputs) if return_outputs else loss

            fast_sft_compute_loss._orig = orig_sft_compute_loss
            sft_mod.SFTTrainer.compute_loss = fast_sft_compute_loss
    except Exception:
        pass

    # 9. Patch soup_cli.trainer.rewind_hf.row_losses for zero-copy row loss calculation
    try:
        import soup_cli.trainer.rewind_hf as rewind_mod
        orig_row_losses = getattr(rewind_mod, "row_losses", None)
        row_losses_from_token_losses = getattr(rewind_mod, "row_losses_from_token_losses", None)
        if orig_row_losses is not None:
            orig_row_losses_clean = getattr(orig_row_losses, "_orig", orig_row_losses)

            def fast_row_losses(logits, labels):
                cached, _, _ = _get_ce_cache(logits)
                if cached is not None and row_losses_from_token_losses is not None:
                    if isinstance(labels, torch.Tensor) and labels.ndim == 2 and cached.ndim == 1 and cached.numel() == labels.numel():
                        cached = cached.reshape(labels.shape)
                    if cached.ndim >= 2:
                        try:
                            res = row_losses_from_token_losses(cached[:, :-1], labels)
                            if isinstance(res, tuple) and len(res) == 2:
                                return res
                        except Exception:
                            try:
                                res = row_losses_from_token_losses(cached[:, :-1].reshape(-1), labels)
                                if isinstance(res, tuple) and len(res) == 2:
                                    return res
                            except Exception:
                                pass
                    else:
                        try:
                            res = row_losses_from_token_losses(cached, labels)
                            if isinstance(res, tuple) and len(res) == 2:
                                return res
                        except Exception:
                            pass
                return orig_row_losses_clean(logits, labels)

            fast_row_losses._orig = orig_row_losses_clean
            rewind_mod.row_losses = fast_row_losses
    except Exception:
        pass


def fast_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Zero-copy fast Shannon entropy retrieval from logits._cached_entropy or chunked calculation."""
    _, cached, _ = _get_ce_cache(logits)
    if cached is not None:
        if cached.shape == logits.shape[:-1]:
            return cached
        if cached.numel() == logits.numel() // logits.shape[-1]:
            return cached.reshape(logits.shape[:-1])
    if not getattr(logits, "is_cuda", False) or logits.numel() == 0:
        try:
            import trl.trainer.utils as trl_utils
            orig_entropy = getattr(trl_utils, "entropy_from_logits", None)
            if orig_entropy is not None and orig_entropy is not fast_entropy_from_logits:
                return orig_entropy(logits)
        except Exception:
            pass
        with torch.no_grad():
            f_logits = logits.float()
            lse = torch.logsumexp(f_logits, dim=-1)
            probs = torch.softmax(f_logits, dim=-1)
            return lse - torch.sum(probs * f_logits, dim=-1)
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


