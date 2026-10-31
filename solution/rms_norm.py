import torch
import triton
import triton.language as tl

# =====================================================================
# 1. FORWARD KERNEL
# =====================================================================
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 512}, num_warps=2, num_stages=2),
        triton.Config({'BLOCK_SIZE': 1024}, num_warps=4, num_stages=2),
        triton.Config({'BLOCK_SIZE': 2048}, num_warps=4, num_stages=3),
        triton.Config({'BLOCK_SIZE': 4096}, num_warps=8, num_stages=3),
    ],
    key=['n_elements'],
)
@triton.jit
def _rmsnorm_fwd_kernel(
    X_ptr,       # Входной тензор [M, N]
    Y_ptr,       # Выходной тензор [M, N]
    W_ptr,       # Веса gamma [N]
    R_ptr,       # Сохраняемый rsqrt (inv_rms) [M] для Backward
    stride_x_m,  # Смещение по строкам X
    stride_y_m,  # Смещение по строкам Y
    N,           # Скрытая размерность (hidden_size)
    eps,         # Epsilon
    BLOCK_SIZE: tl.constexpr,
):
    # Каждый блок/программа обрабатывает ровно одну строку M
    row_idx = tl.program_id(0)
    X_ptr += row_idx * stride_x_m
    Y_ptr += row_idx * stride_y_m

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    # Загружаем строку x и веса gamma в fp32 для максимальной точности
    x = tl.load(X_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    # 1. Вычисляем variance и rsqrt в SRAM
    x_sq = x * x
    var = tl.sum(x_sq, axis=0) / N
    rsqrt = tl.rsqrt(var + eps)

    # 2. Сохраняем rsqrt для обратного прохода
    tl.store(R_ptr + row_idx, rsqrt)

    # 3. Вычисляем выход y = (x * rsqrt) * w
    x_hat = x * rsqrt
    y = x_hat * w

    # Записываем результат обратно в HBM
    tl.store(Y_ptr + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)


# =====================================================================
# 2. BACKWARD KERNEL
# =====================================================================
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 512}, num_warps=2, num_stages=2),
        triton.Config({'BLOCK_SIZE': 1024}, num_warps=4, num_stages=2),
        triton.Config({'BLOCK_SIZE': 2048}, num_warps=4, num_stages=3),
        triton.Config({'BLOCK_SIZE': 4096}, num_warps=8, num_stages=3),
    ],
    key=['n_elements'],
)
@triton.jit
def _rmsnorm_bwd_kernel(
    dY_ptr,      # Входящий градиент [M, N]
    X_ptr,       # Исходный вход [M, N]
    W_ptr,       # Веса gamma [N]
    R_ptr,       # Сохраненные значения rsqrt [M]
    dX_ptr,      # Градиент по входу dL/dX [M, N]
    dW_ptr,      # Накапливаемый градиент по весам dL/dW [N]
    stride_dy_m,
    stride_x_m,
    stride_dx_m,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    dY_ptr += row_idx * stride_dy_m
    X_ptr += row_idx * stride_x_m
    dX_ptr += row_idx * stride_dx_m

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    dy = tl.load(dY_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(X_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rsqrt = tl.load(R_ptr + row_idx).to(tl.float32)

    x_hat = x * rsqrt
    dy_w = dy * w

    # c = mean(dy * w * x_hat)
    c = tl.sum(dy_w * x_hat, axis=0) / N

    # dX = rsqrt * (dy * w - x_hat * c)
    dx = rsqrt * (dy_w - x_hat * c)

    # Вклад текущей строки в градиент весов dW
    dw_row = dy * x_hat

    tl.store(dX_ptr + cols, dx.to(dX_ptr.dtype.element_ty), mask=mask)
    # Атомарно накапливаем dW по всем строкам
    tl.atomic_add(dW_ptr + cols, dw_row, mask=mask)


# =====================================================================
# 3. AUTOGRAD FUNCTION & WRAPPER
# =====================================================================
class TritonRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
        # Запоминаем исходную форму
        shape = x.shape
        x_2d = x.view(-1, shape[-1]).contiguous()
        weight = weight.contiguous()
        M, N = x_2d.shape
        y_2d = torch.empty_like(x_2d)
        rsqrt = torch.empty(M, device=x.device, dtype=torch.float32)

        grid = lambda meta: (M,)
        _rmsnorm_fwd_kernel[grid](
            x_2d,
            y_2d,
            weight,
            rsqrt,
            x_2d.stride(0),
            y_2d.stride(0),
            N,
            eps,
        )
        ctx.save_for_backward(x_2d, weight, rsqrt)
        ctx.eps = eps
        return y_2d.view(*shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, weight, rsqrt = ctx.saved_tensors
        shape = dy.shape
        dy_2d = dy.view(-1, shape[-1]).contiguous()
        M, N = dy_2d.shape
        dx_2d = torch.empty_like(x_2d)
        dw = torch.zeros_like(weight, dtype=torch.float32)

        grid = lambda meta: (M,)
        _rmsnorm_bwd_kernel[grid](
            dy_2d,
            x_2d,
            weight,
            rsqrt,
            dx_2d,
            dw,
            dy_2d.stride(0),
            x_2d.stride(0),
            dx_2d.stride(0),
            N,
        )
        return dx_2d.view(*shape), dw.to(weight.dtype), None


def rms_norm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return TritonRMSNormFunction.apply(x, weight, eps)


# Псевдоним для совместимости с solution/patch.py и solution/test_rms_norm.py
FastRMSNormFn = TritonRMSNormFunction

def patch_qwen2_rmsnorm():
    """Подменяет стандартный Qwen2RMSNorm.forward на наш фьюженный Triton-кернел."""
    from transformers.models.qwen2 import modeling_qwen2

    original = modeling_qwen2.Qwen2RMSNorm.forward

    def forward(self, hidden_states):
        # Если тензор на CPU (например, в юнит-тестах Soup с фиктивными данными) — отдаем оригиналу
        if not hidden_states.is_cuda:
            return original(self, hidden_states)
        
        # У слоя нормализации epsilon лежит в variance_epsilon или eps
        eps = getattr(self, "variance_epsilon", getattr(self, "eps", 1e-6))
        return rms_norm_triton(hidden_states, self.weight, eps)

    modeling_qwen2.Qwen2RMSNorm.forward = forward