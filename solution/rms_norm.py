"""
Fused RMSNorm forward + backward (Стратегия №2: бьём по ВРЕМЕНИ).

=== ЛИКБЕЗ ===
RMSNorm - memory-bound операция (арифметики мало, байт много). Версия PyTorch
(cast -> pow -> mean -> rsqrt -> mul -> cast -> mul) = ~7 отдельных кернелов, каждый
читает/пишет VRAM. У Qwen2.5-1.5B таких норм 57 (28*2 + финальная), и ещё столько же
в backward. Здесь: ОДИН проход - строка (1536 чисел) лежит в регистрах, считаем всё
сразу, пишем результат и один скаляр r = 1/RMS на токен для backward.

Формулы (xhat = x*r,  r = rsqrt(mean(x^2)+eps)):
  forward :  y  = w * xhat
  backward:  dxhat = dy * w
             dx = r * (dxhat - xhat * mean(dxhat * xhat))
             dw = sum_по_токенам(dy * xhat)        (нужно только если w обучается)

Важно: HF кастит xhat в dtype входа ДО умножения на w. Повторяем это, чтобы
численно совпадать с базой (иначе лосс может уехать).

=== ИСТОЧНИКИ ИДЕЙ (код НЕ копировался, написан с нуля) ===
- Формулы RMSNorm: Zhang & Sennrich, "Root Mean Square Layer Normalization", 2019;
  градиент выведен вручную (см. формулы выше).
- Общий приём "сохранить 1 скаляр rstd на строку, копить частичный dw в регистрах
  и досуммировать вне кернела" описан в официальном туториале Triton (Layer Norm).
  Здесь только идея; кернелы туториала не использованы.

=== РУЧКИ ===
BLOCK      = next_pow2(D). Для D=1536 это 2048 (25% лишних lanes под маской - норм).
NUM_WARPS  4 для BLOCK<=2048, 8 для больших. Фиксируем константами (автотюнинг запрещён).
ROWS_PER_SM множитель размера grid в backward (persistent-стиль для dw).
"""
import functools
import torch
import triton
import triton.language as tl

ROWS_PER_SM = 4


@triton.jit
def _rmsnorm_fwd_kernel(
    X,           # Входной тензор [M, D]
    W,           # Веса gamma [D]
    Y,           # Выходной тензор [M, D]
    R,           # Сохраняемый rsqrt (inv_rms) [M] для Backward
    x_stride,    # Смещение по строкам X
    y_stride,    # Смещение по строкам Y
    D,           # Скрытая размерность (hidden_size)
    eps,         # Epsilon
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    x = tl.load(X + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 0) / D + eps)
    xn = (x * r).to(X.dtype.element_ty)                    # как в HF: cast в dtype входа
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    y = xn.to(tl.float32) * w
    tl.store(Y + row * y_stride + cols, y.to(Y.dtype.element_ty), mask=mask)
    tl.store(R + row, r)


@triton.jit
def _rmsnorm_bwd_kernel(
    DY, X, W, R, DX, DWP,
    dy_stride, x_stride, dx_stride, M, D, ROWS_PER_PROG,
    BLOCK: tl.constexpr, COMPUTE_DW: tl.constexpr,
):
    # Каждая программа обрабатывает ROWS_PER_PROG подряд идущих строк и копит
    # частичный dw в регистрах (чтобы не делать атомики на каждую строку).
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    cmask = cols < D
    w = tl.load(W + cols, mask=cmask, other=0.0).to(tl.float32)
    if COMPUTE_DW:
        dw = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(0, ROWS_PER_PROG):
        row = pid * ROWS_PER_PROG + i
        ok = row < M
        m = cmask & ok
        row64 = row.to(tl.int64)
        row_safe = tl.minimum(row64, (M - 1).to(tl.int64))
        dy = tl.load(DY + row_safe * dy_stride + cols, mask=m, other=0.0).to(tl.float32)
        x = tl.load(X + row_safe * x_stride + cols, mask=m, other=0.0).to(tl.float32)
        r = tl.load(R + row_safe, mask=ok, other=0.0)
        xhat = x * r
        xn = xhat.to(X.dtype.element_ty).to(tl.float32)
        dxhat = dy * w
        c = tl.sum(dxhat * xhat, 0) / D
        dx = r * (dxhat - xhat * c)
        tl.store(DX + row_safe * dx_stride + cols, dx.to(DX.dtype.element_ty), mask=m)
        if COMPUTE_DW:
            dw += dy * xn
    if COMPUTE_DW:
        tl.store(DWP + pid.to(tl.int64) * D + cols, dw, mask=cmask)


@functools.lru_cache(maxsize=None)
def _sm_count(dev_index):
    if not torch.cuda.is_available():
        return 40
    dev_index = 0 if dev_index is None else dev_index
    return torch.cuda.get_device_properties(dev_index).multi_processor_count


def _cfg(D):
    block = triton.next_power_of_2(D)
    return block, (4 if block <= 2048 else 8)


class FastRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
        out_dtype = torch.promote_types(x.dtype, weight.dtype)
        if not x.is_cuda:
            # Fallback для CPU-тензоров (напр. юнит-тесты без GPU)
            dt = x.dtype
            xf = x.float()
            xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
            y = (weight * xf.to(dt)).to(out_dtype)
            ctx.save_for_backward(x, weight)
            ctx.is_cuda = False
            ctx.eps = eps
            return y

        shape = x.shape
        D = shape[-1]
        x2 = x.reshape(-1, D).contiguous()
        weight = weight.contiguous()
        M = x2.shape[0]

        if M == 0:
            ctx.save_for_backward(x2, weight, torch.empty(0, dtype=torch.float32, device=x.device))
            ctx.is_cuda = True
            ctx.shape = shape
            ctx.eps = eps
            return torch.empty(shape, dtype=out_dtype, device=x.device)

        block, nw = _cfg(D)
        y = torch.empty((M, D), dtype=out_dtype, device=x.device)
        r = torch.empty(M, dtype=torch.float32, device=x.device)
        _rmsnorm_fwd_kernel[(M,)](
            x2,
            weight,
            y,
            r,
            x2.stride(0),
            y.stride(0),
            D,
            eps,
            BLOCK=block,
            num_warps=nw,
        )
        ctx.save_for_backward(x2, weight, r)
        ctx.is_cuda = True
        ctx.shape = shape
        ctx.eps = eps
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        if not getattr(ctx, "is_cuda", True):
            # CPU fallback backward via autograd
            x, weight = ctx.saved_tensors
            with torch.enable_grad():
                x_detach = x.detach().requires_grad_(ctx.needs_input_grad[0])
                w_detach = weight.detach().requires_grad_(ctx.needs_input_grad[1])
                dt = x_detach.dtype
                xf = x_detach.float()
                xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + ctx.eps)
                out_dtype = torch.promote_types(x_detach.dtype, w_detach.dtype)
                y = (w_detach * xf.to(dt)).to(out_dtype)
                torch.autograd.backward(y, dy)
                dx = x_detach.grad
                dw = w_detach.grad
            return dx, dw, None

        x2, weight, r = ctx.saved_tensors
        shape = dy.shape
        D = shape[-1]
        M = x2.shape[0]

        if M == 0:
            dx = torch.empty_like(dy) if ctx.needs_input_grad[0] else None
            dw = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
            return dx, dw, None

        dy2 = dy.reshape(-1, D).contiguous()
        block, nw = _cfg(D)
        dx = torch.empty_like(x2)
        compute_dw = ctx.needs_input_grad[1]  # w заморожен -> False, dw не считаем

        dev_idx = (
            x2.device.index
            if x2.device.index is not None
            else (torch.cuda.current_device() if torch.cuda.is_available() else 0)
        )
        grid = min(M, _sm_count(dev_idx) * ROWS_PER_SM)
        rows_per_prog = triton.cdiv(M, grid)
        grid = triton.cdiv(M, rows_per_prog)
        dwp = (
            torch.empty((grid, D), dtype=torch.float32, device=x2.device)
            if compute_dw
            else torch.empty((1, D), dtype=torch.float32, device=x2.device)
        )
        _rmsnorm_bwd_kernel[(grid,)](
            dy2,
            x2,
            weight,
            r,
            dx,
            dwp,
            dy2.stride(0),
            x2.stride(0),
            dx.stride(0),
            M,
            D,
            rows_per_prog,
            BLOCK=block,
            COMPUTE_DW=compute_dw,
            num_warps=nw,
        )
        dw = dwp.sum(0).to(weight.dtype) if compute_dw else None
        dx_out = dx.view(ctx.shape) if ctx.needs_input_grad[0] else None
        return dx_out, dw, None


# Псевдонимы и интерфейсы для совместимости
TritonRMSNormFunction = FastRMSNormFn


def rms_norm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return FastRMSNormFn.apply(x, weight, eps)


def patch_qwen2_rmsnorm():
    """Подменяет стандартный Qwen2RMSNorm.forward на наш фьюженный Triton-кернел."""
    from transformers.models.qwen2 import modeling_qwen2

    original = modeling_qwen2.Qwen2RMSNorm.forward

    def forward(self, hidden_states):
        # Если тензор на CPU (например, в юнит-тестах Soup с фиктивными данными) — отдаем оригиналу
        if not hidden_states.is_cuda:
            return original(self, hidden_states)

        eps = getattr(self, "variance_epsilon", getattr(self, "eps", 1e-6))
        return FastRMSNormFn.apply(hidden_states, self.weight, eps)

    modeling_qwen2.Qwen2RMSNorm.forward = forward
