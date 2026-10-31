"""
Fused RMSNorm forward + backward.

Оптимальные параметры, найденные через автотюнинг на Kaggle T4:
- FWD: BLOCK: 2048, num_warps: 4, num_stages: 2
- BWD: BLOCK: 2048, num_warps: 4, num_stages: 2
"""
import functools
import torch
import triton
import triton.language as tl

ROWS_PER_SM = 4

# Параметры из автотюнинга:
BLOCK_FWD = 2048
NUM_WARPS_FWD = 4
NUM_STAGES_FWD = 2

BLOCK_BWD = 2048
NUM_WARPS_BWD = 4
NUM_STAGES_BWD = 2


# @triton.autotune(
#     configs=[
#         triton.Config({'BLOCK': 2048}, num_warps=2, num_stages=2),
#         triton.Config({'BLOCK': 2048}, num_warps=4, num_stages=2),
#         triton.Config({'BLOCK': 2048}, num_warps=8, num_stages=2),
#         triton.Config({'BLOCK': 4096}, num_warps=4, num_stages=2),
#         triton.Config({'BLOCK': 4096}, num_warps=8, num_stages=2),
#     ],
#     key=['D'],
# )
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


# @triton.autotune(
#     configs=[
#         triton.Config({'BLOCK': 2048}, num_warps=2, num_stages=2),
#         triton.Config({'BLOCK': 2048}, num_warps=4, num_stages=2),
#         triton.Config({'BLOCK': 2048}, num_warps=8, num_stages=2),
#         triton.Config({'BLOCK': 4096}, num_warps=4, num_stages=2),
#         triton.Config({'BLOCK': 4096}, num_warps=8, num_stages=2),
#     ],
#     key=['D'],
# )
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


# Удобные атрибуты на случай проверки параметров
_rmsnorm_fwd_kernel.best_config = triton.Config({'BLOCK': BLOCK_FWD}, num_warps=NUM_WARPS_FWD, num_stages=NUM_STAGES_FWD)
_rmsnorm_bwd_kernel.best_config = triton.Config({'BLOCK': BLOCK_BWD}, num_warps=NUM_WARPS_BWD, num_stages=NUM_STAGES_BWD)


@functools.lru_cache(maxsize=None)
def _sm_count(dev_index):
    if not torch.cuda.is_available():
        return 40
    dev_index = 0 if dev_index is None else dev_index
    return torch.cuda.get_device_properties(dev_index).multi_processor_count


def _cfg(D):
    block = triton.next_power_of_2(D)
    return block, (NUM_WARPS_FWD if block <= 2048 else 8)


class FastRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
        out_dtype = torch.promote_types(x.dtype, weight.dtype)
        if not getattr(x, "is_cuda", False) or not getattr(weight, "is_cuda", False):
            # Fallback для CPU-тензоров (напр. юнит-тесты без GPU)
            if getattr(weight, "device", None) != x.device:
                weight = weight.to(x.device)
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

        y = torch.empty((M, D), dtype=out_dtype, device=x.device)
        r = torch.empty(M, dtype=torch.float32, device=x.device)
        block_fwd = max(BLOCK_FWD, triton.next_power_of_2(D))
        num_warps_fwd = NUM_WARPS_FWD if block_fwd <= 2048 else 8
        _rmsnorm_fwd_kernel[(M,)](
            x2,
            weight,
            y,
            r,
            x2.stride(0),
            y.stride(0),
            D,
            eps,
            BLOCK=block_fwd,
            num_warps=num_warps_fwd,
            num_stages=NUM_STAGES_FWD,
        )
        ctx.save_for_backward(x2, weight, r)
        ctx.is_cuda = True
        ctx.shape = shape
        ctx.eps = eps
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        if not ctx.needs_input_grad[0] and not ctx.needs_input_grad[1]:
            return None, None, None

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
                torch.autograd.backward(y, dy.to(y.device))
                dx = x_detach.grad if ctx.needs_input_grad[0] else None
                dw = w_detach.grad if ctx.needs_input_grad[1] else None
            return dx, dw, None

        x2, weight, r = ctx.saved_tensors
        if not getattr(dy, "is_cuda", False):
            dy = dy.to(x2.device)
        shape = dy.shape
        D = shape[-1]
        M = x2.shape[0]

        if M == 0:
            dx = torch.empty_like(dy) if ctx.needs_input_grad[0] else None
            dw = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
            return dx, dw, None

        dy2 = dy.reshape(-1, D).contiguous()
        dx = torch.empty_like(x2)
        compute_dw = ctx.needs_input_grad[1]  # w заморожен -> False, dw не считаем

        if not compute_dw:
            grid_size = M
            rows_per_prog = 1
            dwp = x2  # COMPUTE_DW is False so DWP is never read or written
        else:
            dev_idx = (
                x2.device.index
                if x2.device.index is not None
                else (torch.cuda.current_device() if torch.cuda.is_available() else 0)
            )
            grid_size = min(M, _sm_count(dev_idx) * ROWS_PER_SM)
            rows_per_prog = triton.cdiv(M, grid_size)
            grid_size = triton.cdiv(M, rows_per_prog)
            dwp = torch.empty((grid_size, D), dtype=torch.float32, device=x2.device)

        block_bwd = max(BLOCK_BWD, triton.next_power_of_2(D))
        num_warps_bwd = NUM_WARPS_BWD if block_bwd <= 2048 else 8
        _rmsnorm_bwd_kernel[(grid_size,)](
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
            BLOCK=block_bwd,
            COMPUTE_DW=compute_dw,
            num_warps=num_warps_bwd,
            num_stages=NUM_STAGES_BWD,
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
        # Если тензор на CPU или веса на CPU (например, в юнит-тестах Soup с фиктивными данными) — отдаем оригиналу
        if (
            not getattr(hidden_states, "is_cuda", False)
            or not getattr(self.weight, "is_cuda", False)
            or getattr(hidden_states, "ndim", 0) < 2
        ):
            return original(self, hidden_states)

        eps = getattr(self, "variance_epsilon", getattr(self, "eps", 1e-6))
        return FastRMSNormFn.apply(hidden_states, self.weight, eps)

    modeling_qwen2.Qwen2RMSNorm.forward = forward
