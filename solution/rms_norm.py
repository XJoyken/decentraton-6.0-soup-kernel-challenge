"""
Fused RMSNorm forward + backward  (Стратегия №2: бьём по ВРЕМЕНИ).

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
def _rms_fwd_kernel(X, W, Y, R, x_stride, y_stride, D, eps, BLOCK: tl.constexpr):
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


@triton.jit(do_not_specialize=["M", "ROWS_PER_PROG"])
def _rms_bwd_kernel(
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
    dw = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(0, ROWS_PER_PROG):
        row = pid * ROWS_PER_PROG + i
        ok = row < M
        m = cmask & ok
        row64 = row.to(tl.int64)
        dy = tl.load(DY + row64 * dy_stride + cols, mask=m, other=0.0).to(tl.float32)
        x = tl.load(X + row64 * x_stride + cols, mask=m, other=0.0).to(tl.float32)
        r = tl.load(R + row, mask=ok, other=0.0)
        xhat = x * r
        dxhat = dy * w
        c = tl.sum(dxhat * xhat, 0) / D
        dx = r * (dxhat - xhat * c)
        tl.store(DX + row64 * dx_stride + cols, dx.to(DX.dtype.element_ty), mask=m)
        if COMPUTE_DW:
            dw += dy * xhat
    if COMPUTE_DW:
        tl.store(DWP + pid * D + cols, dw, mask=cmask)


@functools.lru_cache(maxsize=None)
def _sm_count(dev_index):
    return torch.cuda.get_device_properties(dev_index).multi_processor_count


def _cfg(D):
    block = triton.next_power_of_2(D)
    return block, (4 if block <= 2048 else 8)


class FastRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        shape = x.shape
        D = shape[-1]
        x2 = x.reshape(-1, D).contiguous()
        M = x2.shape[0]
        block, nw = _cfg(D)
        out_dtype = torch.promote_types(x.dtype, w.dtype)  # как `weight * hs` в HF
        y = torch.empty((M, D), dtype=out_dtype, device=x.device)
        r = torch.empty(M, dtype=torch.float32, device=x.device)
        _rms_fwd_kernel[(M,)](x2, w, y, r, x2.stride(0), y.stride(0), D, eps,
                              BLOCK=block, num_warps=nw)
        ctx.save_for_backward(x2, w, r)
        ctx.shape = shape
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy):
        x2, w, r = ctx.saved_tensors
        M, D = x2.shape
        block, nw = _cfg(D)
        dy2 = dy.reshape(-1, D).contiguous()
        dx = torch.empty_like(x2)
        compute_dw = ctx.needs_input_grad[1]       # w заморожен -> False, dw не считаем

        grid = min(M, _sm_count(x2.device.index or 0) * ROWS_PER_SM)
        rows_per_prog = triton.cdiv(M, grid)
        grid = triton.cdiv(M, rows_per_prog)
        dwp = (torch.empty((grid, D), dtype=torch.float32, device=x2.device)
               if compute_dw else dx)               # dx как «пустышка» для указателя
        _rms_bwd_kernel[(grid,)](dy2, x2, w, r, dx, dwp,
                                 dy2.stride(0), x2.stride(0), dx.stride(0),
                                 M, D, rows_per_prog,
                                 BLOCK=block, COMPUTE_DW=compute_dw, num_warps=nw)
        dw = dwp.sum(0).to(w.dtype) if compute_dw else None
        return dx.view(ctx.shape), dw, None
