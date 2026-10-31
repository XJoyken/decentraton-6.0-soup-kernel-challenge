"""
Fused Cross-Entropy forward & backward in Triton.
Includes both standalone fused_cross_entropy (on full logits) and memory-fused linear_ce.
"""
import torch
import triton
import triton.language as tl

# =====================================================================
# Оптимальные параметры, найденные через автотюнинг на Kaggle T4:
# FWD: BLOCK_SIZE: 8192, num_warps: 8, num_stages: 2
# BWD: BLOCK_SIZE: 2048, num_warps: 8, num_stages: 2
# =====================================================================
BLOCK_SIZE_FWD = 8192
NUM_WARPS_FWD = 8
NUM_STAGES_FWD = 2

BLOCK_SIZE_BWD = 2048
NUM_WARPS_BWD = 8
NUM_STAGES_BWD = 2


# =====================================================================
# 1. FORWARD KERNEL (Stream over Vocabulary columns in SRAM)
# =====================================================================
# @triton.autotune(
#     configs=[
#         triton.Config({'BLOCK_SIZE': 1024}, num_warps=4, num_stages=2),
#         triton.Config({'BLOCK_SIZE': 2048}, num_warps=4, num_stages=2),
#         triton.Config({'BLOCK_SIZE': 2048}, num_warps=8, num_stages=2),
#         triton.Config({'BLOCK_SIZE': 4096}, num_warps=4, num_stages=2),
#         triton.Config({'BLOCK_SIZE': 4096}, num_warps=8, num_stages=2),
#         triton.Config({'BLOCK_SIZE': 8192}, num_warps=8, num_stages=2),
#         triton.Config({'BLOCK_SIZE': 8192}, num_warps=16, num_stages=2),
#     ],
#     key=['V'],
# )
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
    # Смещаем указатели на текущую строку токена
    logits_ptr += row_idx * stride_logits_n
    target_idx = tl.load(targets_ptr + row_idx)

    # Игнорируемые токены (например, padding index -100)
    valid = (target_idx >= 0) & (target_idx < V)
    if not valid:
        tl.store(loss_ptr + row_idx, 0.0)
        tl.store(lse_ptr + row_idx, 0.0)
    else:
        # Аккумуляторы для Online LogSumExp в fp32
        m_row = -float('inf')
        d_row = 0.0
        z_target = 0.0

        # Стриминг по колонкам словаря блоками BLOCK_SIZE
        for col_off in range(0, V, BLOCK_SIZE):
            cols = col_off + tl.arange(0, BLOCK_SIZE)
            mask = cols < V

            # Загружаем блок логитов в fp32
            z_chunk = tl.load(logits_ptr + cols, mask=mask, other=-float('inf')).to(tl.float32)

            # 1. Находим локальный максимум блока
            m_chunk = tl.max(z_chunk, axis=0)
            m_new = tl.maximum(m_row, m_chunk)

            # 2. Пересчитываем экспоненциальную сумму (Online Rescaling)
            d_row = d_row * tl.exp(m_row - m_new) + tl.sum(tl.exp(z_chunk - m_new), axis=0)
            m_row = m_new

            # Запоминаем логит правильного токена z_{i, y_i}
            target_mask = cols == target_idx
            z_target += tl.sum(tl.where(target_mask, z_chunk, 0.0), axis=0)

        # Итоговый LogSumExp и Loss
        lse_i = m_row + tl.log(d_row)
        loss_i = lse_i - z_target

        tl.store(lse_ptr + row_idx, lse_i)
        tl.store(loss_ptr + row_idx, loss_i)


# =====================================================================
# 2. BACKWARD KERNEL
# =====================================================================
# @triton.autotune(
#     configs=[
#         triton.Config({'BLOCK_SIZE': 1024}, num_warps=4, num_stages=2),
#         triton.Config({'BLOCK_SIZE': 2048}, num_warps=4, num_stages=2),
#         triton.Config({'BLOCK_SIZE': 2048}, num_warps=8, num_stages=2),
#         triton.Config({'BLOCK_SIZE': 4096}, num_warps=4, num_stages=2),
#         triton.Config({'BLOCK_SIZE': 4096}, num_warps=8, num_stages=2),
#         triton.Config({'BLOCK_SIZE': 8192}, num_warps=8, num_stages=2),
#         triton.Config({'BLOCK_SIZE': 8192}, num_warps=16, num_stages=2),
#     ],
#     key=['V'],
# )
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
):
    row_idx = tl.program_id(0).to(tl.int64)
    logits_ptr += row_idx * stride_logits_n
    dlogits_ptr += row_idx * stride_dlogits_n
    target_idx = tl.load(targets_ptr + row_idx)
    dloss = tl.load(dloss_ptr + row_idx).to(tl.float32)

    # Для padding токенов градиент нулевой
    valid = (target_idx >= 0) & (target_idx < V) & (dloss != 0.0)
    if not valid:
        for col_off in range(0, V, BLOCK_SIZE):
            cols = col_off + tl.arange(0, BLOCK_SIZE)
            mask = cols < V
            tl.store(dlogits_ptr + cols, 0.0, mask=mask)
    else:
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


# Удобные атрибуты на случай проверки параметров
_cross_entropy_fwd_kernel.best_config = triton.Config({'BLOCK_SIZE': BLOCK_SIZE_FWD}, num_warps=NUM_WARPS_FWD, num_stages=NUM_STAGES_FWD)
_cross_entropy_bwd_kernel.best_config = triton.Config({'BLOCK_SIZE': BLOCK_SIZE_BWD}, num_warps=NUM_WARPS_BWD, num_stages=NUM_STAGES_BWD)


# =====================================================================
# 3. PYTORCH AUTOGRAD FUNCTION
# =====================================================================
class FusedCrossEntropyFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100):
        logits = logits.contiguous()
        targets = targets.contiguous()
        shape_2d = logits.view(-1, logits.shape[-1])
        targets_1d = targets.view(-1)
        N, V = shape_2d.shape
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
        ctx.ignore_index = ignore_index
        return loss

    @staticmethod
    def backward(ctx, dloss: torch.Tensor):
        logits, targets, lse = ctx.saved_tensors
        dloss = dloss.contiguous()
        N, V = logits.shape
        if dloss.numel() == 1:
            dloss_1d = dloss.expand(N).contiguous()
        else:
            dloss_1d = dloss.view(-1)
        dlogits = torch.empty_like(logits)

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
            num_warps=NUM_WARPS_BWD,
            num_stages=NUM_STAGES_BWD,
        )
        return dlogits, None, None


def fused_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
    return FusedCrossEntropyFunction.apply(logits, targets, ignore_index)


# =====================================================================
# 4. FUSED LINEAR + CE (для экономии памяти и совместимости с patch.py)
# =====================================================================
IGNORE_INDEX = -100
CHUNK = 256
BLOCK = 4096
NUM_WARPS = 8
GRAD_SCALE = 256.0
COMPUTE_DTYPE = torch.float16


@triton.jit
def _ce_stats_kernel(
    X_ptr,
    X_stride,
    Y_ptr,
    Loss_ptr,
    Ent_ptr,
    Hit_ptr,
    V,
    IGNORE: tl.constexpr,
    GRAD_SCALE: tl.constexpr,
    WRITE_GRAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    X_ptr += row.to(tl.int64) * X_stride
    y = tl.load(Y_ptr + row)
    valid = y != IGNORE
    y_safe = tl.where(valid, y, 0)
    x_y = tl.load(X_ptr + y_safe).to(tl.float32)

    m = float("-inf")
    d = 0.0
    best = 0
    for off in range(0, V, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        x = tl.load(X_ptr + cols, mask=cols < V, other=float("-inf")).to(tl.float32)
        blk_max = tl.max(x, 0)
        blk_arg = tl.argmax(x, 0) + off
        best = tl.where(blk_max > m, blk_arg, best)
        m_new = tl.maximum(m, blk_max)
        d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), 0)
        m = m_new
    lse = m + tl.log(d)
    tl.store(Loss_ptr + row, tl.where(valid, lse - x_y, 0.0))
    tl.store(Hit_ptr + row, tl.where(valid & (best == y), 1.0, 0.0))

    scale = tl.where(valid, GRAD_SCALE, 0.0)
    px = 0.0
    for off in range(0, V, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        cmask = cols < V
        x = tl.load(X_ptr + cols, mask=cmask, other=float("-inf")).to(tl.float32)
        p = tl.exp(x - lse)
        px += tl.sum(tl.where(cmask, p * x, 0.0), 0)
        if WRITE_GRAD:
            g = (p - tl.where(cols == y_safe, 1.0, 0.0)) * scale
            tl.store(X_ptr + cols, g.to(X_ptr.dtype.element_ty), mask=cmask)
    tl.store(Ent_ptr + row, lse - px)


class _LinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, weight, labels):
        M, D = h.shape
        V = weight.shape[0]
        need_grad = ctx.needs_input_grad[0]
        hc = h.to(COMPUTE_DTYPE).contiguous()
        Wc = weight if weight.dtype == COMPUTE_DTYPE else weight.to(COMPUTE_DTYPE)
        dev = h.device
        loss_rows = torch.empty(M, dtype=torch.float32, device=dev)
        ent_rows = torch.empty(M, dtype=torch.float32, device=dev)
        hit_rows = torch.empty(M, dtype=torch.float32, device=dev)
        grad_h = torch.empty(M, D, dtype=COMPUTE_DTYPE, device=dev) if need_grad else None
        for s in range(0, M, CHUNK):
            e = min(s + CHUNK, M)
            logits = hc[s:e] @ Wc.t()
            _ce_stats_kernel[(e - s,)](
                logits, logits.stride(0), labels[s:e], loss_rows[s:e], ent_rows[s:e],
                hit_rows[s:e], V, IGNORE=IGNORE_INDEX, GRAD_SCALE=GRAD_SCALE,
                WRITE_GRAD=need_grad, BLOCK=BLOCK, num_warps=NUM_WARPS)
            if need_grad:
                torch.mm(logits, Wc, out=grad_h[s:e])
        ctx.h_dtype = h.dtype
        if need_grad:
            ctx.save_for_backward(grad_h)
        ctx.mark_non_differentiable(loss_rows, ent_rows, hit_rows)
        return loss_rows.sum(), loss_rows, ent_rows, hit_rows

    @staticmethod
    def backward(ctx, grad_out, *_):
        (grad_h,) = ctx.saved_tensors
        g = grad_h.float() * (grad_out / GRAD_SCALE)
        return g.to(ctx.h_dtype), None, None


def linear_ce(h, weight, labels):
    return _LinearCE.apply(h, weight, labels.contiguous())


# =====================================================================
# 5. MONKEY-PATCH ДЛЯ CROSS-ENTROPY
# =====================================================================
def patch_qwen2_loss():
    """Подменяет стандартный CrossEntropyLoss в PyTorch на наш Fused Cross-Entropy в Triton."""
    import torch.nn as nn
    import torch.nn.functional as F

    orig_ce_forward = nn.CrossEntropyLoss.forward
    orig_f_cross_entropy = F.cross_entropy

    def custom_ce_forward(self, input: torch.Tensor, target: torch.Tensor):
        # Безопасный fallback для CPU, весов классов и label_smoothing
        if not input.is_cuda or self.weight is not None or getattr(self, "label_smoothing", 0.0) != 0.0:
            return orig_ce_forward(self, input, target)

        ignore_idx = getattr(self, "ignore_index", -100)
        losses = fused_cross_entropy(input, target, ignore_index=ignore_idx)

        if self.reduction == "mean":
            valid_mask = target.view(-1) != ignore_idx
            return losses.sum() / valid_mask.sum().clamp(min=1)
        elif self.reduction == "sum":
            return losses.sum()
        return losses.view_as(target)

    def custom_f_cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100,
                               reduce=None, reduction="mean", label_smoothing=0.0):
        if not input.is_cuda or weight is not None or label_smoothing != 0.0:
            return orig_f_cross_entropy(input, target, weight=weight, size_average=size_average,
                                        ignore_index=ignore_index, reduce=reduce,
                                        reduction=reduction, label_smoothing=label_smoothing)

        losses = fused_cross_entropy(input, target, ignore_index=ignore_index)
        if reduction == "mean":
            valid_mask = target.view(-1) != ignore_index
            return losses.sum() / valid_mask.sum().clamp(min=1)
        elif reduction == "sum":
            return losses.sum()
        return losses.view_as(target)

    nn.CrossEntropyLoss.forward = custom_ce_forward
    F.cross_entropy = custom_f_cross_entropy

