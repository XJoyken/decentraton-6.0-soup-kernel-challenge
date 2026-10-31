"""
Fused Rotary Position Embedding (RoPE) forward & backward in Triton.
Replaces HuggingFace apply_rotary_pos_emb in Qwen2.
"""
import torch
import triton
import triton.language as tl


# =====================================================================
# 1. FORWARD KERNEL (3D Hardware Grid (S, H, B))
# =====================================================================
@triton.jit
def _rope_fwd_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr,
    stride_x_b, stride_x_h, stride_x_s, stride_x_d,
    stride_c_b, stride_c_h, stride_c_s, stride_c_d,
    stride_o_b, stride_o_h, stride_o_s, stride_o_d,
    HALF: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    # Base pointers for this token in head
    base_x = b * stride_x_b + h * stride_x_h + s * stride_x_s
    base_c = b * stride_c_b + h * stride_c_h + s * stride_c_s
    base_o = b * stride_o_b + h * stride_o_h + s * stride_o_s

    cols = tl.arange(0, BLOCK_D)
    mask = cols < HALF

    # Load first half and second half of x
    x1 = tl.load(x_ptr + base_x + cols * stride_x_d, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + base_x + (cols + HALF) * stride_x_d, mask=mask, other=0.0).to(tl.float32)

    # Load cos and sin for both halves
    c1 = tl.load(cos_ptr + base_c + cols * stride_c_d, mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(cos_ptr + base_c + (cols + HALF) * stride_c_d, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + base_c + cols * stride_c_d, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_ptr + base_c + (cols + HALF) * stride_c_d, mask=mask, other=0.0).to(tl.float32)

    # Rotary transformation:
    # y1 = x1 * cos1 - x2 * sin1
    # y2 = x2 * cos2 + x1 * sin2
    y1 = x1 * c1 - x2 * s1
    y2 = x2 * c2 + x1 * s2

    tl.store(out_ptr + base_o + cols * stride_o_d, y1.to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(out_ptr + base_o + (cols + HALF) * stride_o_d, y2.to(out_ptr.dtype.element_ty), mask=mask)


# =====================================================================
# 2. BACKWARD KERNEL (3D Hardware Grid (S, H, B))
# =====================================================================
@triton.jit
def _rope_bwd_kernel(
    grad_ptr, cos_ptr, sin_ptr, dx_ptr,
    stride_g_b, stride_g_h, stride_g_s, stride_g_d,
    stride_c_b, stride_c_h, stride_c_s, stride_c_d,
    stride_dx_b, stride_dx_h, stride_dx_s, stride_dx_d,
    HALF: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    base_g = b * stride_g_b + h * stride_g_h + s * stride_g_s
    base_c = b * stride_c_b + h * stride_c_h + s * stride_c_s
    base_dx = b * stride_dx_b + h * stride_dx_h + s * stride_dx_s

    cols = tl.arange(0, BLOCK_D)
    mask = cols < HALF

    g1 = tl.load(grad_ptr + base_g + cols * stride_g_d, mask=mask, other=0.0).to(tl.float32)
    g2 = tl.load(grad_ptr + base_g + (cols + HALF) * stride_g_d, mask=mask, other=0.0).to(tl.float32)

    c1 = tl.load(cos_ptr + base_c + cols * stride_c_d, mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(cos_ptr + base_c + (cols + HALF) * stride_c_d, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + base_c + cols * stride_c_d, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_ptr + base_c + (cols + HALF) * stride_c_d, mask=mask, other=0.0).to(tl.float32)

    # Transposed Jacobian:
    # dx1 = g1 * cos1 + g2 * sin2
    # dx2 = g2 * cos2 - g1 * sin1
    dx1 = g1 * c1 + g2 * s2
    dx2 = g2 * c2 - g1 * s1

    tl.store(dx_ptr + base_dx + cols * stride_dx_d, dx1.to(dx_ptr.dtype.element_ty), mask=mask)
    tl.store(dx_ptr + base_dx + (cols + HALF) * stride_dx_d, dx2.to(dx_ptr.dtype.element_ty), mask=mask)


# Удобные атрибуты для совместимости
_rope_fwd_kernel.best_config = triton.Config({'BLOCK_D': 64}, num_warps=2, num_stages=2)
_rope_bwd_kernel.best_config = triton.Config({'BLOCK_D': 64}, num_warps=2, num_stages=2)


def _launch_rope_fwd(x, cos, sin):
    B, H, S, D = x.shape
    HALF = D // 2
    block_d = triton.next_power_of_2(HALF)

    if cos.shape != x.shape:
        cos = cos.expand(B, H, S, D)
        sin = sin.expand(B, H, S, D)

    out = torch.empty_like(x)
    if B * H * S * D == 0:
        return out

    grid = (S, H, B)
    _rope_fwd_kernel[grid](
        x, cos, sin, out,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        cos.stride(0), cos.stride(1), cos.stride(2), cos.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        HALF=HALF, BLOCK_D=block_d,
        num_warps=2, num_stages=2,
    )
    return out


def _launch_rope_bwd(grad_output, cos, sin):
    B, H, S, D = grad_output.shape
    HALF = D // 2
    block_d = triton.next_power_of_2(HALF)

    if cos.shape != grad_output.shape:
        cos = cos.expand(B, H, S, D)
        sin = sin.expand(B, H, S, D)

    dx = torch.empty_like(grad_output)
    if B * H * S * D == 0:
        return dx

    grid = (S, H, B)
    _rope_bwd_kernel[grid](
        grad_output, cos, sin, dx,
        grad_output.stride(0), grad_output.stride(1), grad_output.stride(2), grad_output.stride(3),
        cos.stride(0), cos.stride(1), cos.stride(2), cos.stride(3),
        dx.stride(0), dx.stride(1), dx.stride(2), dx.stride(3),
        HALF=HALF, BLOCK_D=block_d,
        num_warps=2, num_stages=2,
    )
    return dx


def _rotate_half_ref(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _cpu_rope_forward(x, cos, sin):
    if getattr(cos, "device", None) != x.device:
        cos = cos.to(x.device)
    if getattr(sin, "device", None) != x.device:
        sin = sin.to(x.device)
    if cos.shape != x.shape:
        cos = cos.expand_as(x)
        sin = sin.expand_as(x)
    return (x * cos) + (_rotate_half_ref(x) * sin)


def _cpu_rope_backward(grad_output, cos, sin):
    if getattr(cos, "device", None) != grad_output.device:
        cos = cos.to(grad_output.device)
    if getattr(sin, "device", None) != grad_output.device:
        sin = sin.to(grad_output.device)
    if cos.shape != grad_output.shape:
        cos = cos.expand_as(grad_output)
        sin = sin.expand_as(grad_output)
    HALF = grad_output.shape[-1] // 2
    g1 = grad_output[..., :HALF]
    g2 = grad_output[..., HALF:]
    c1 = cos[..., :HALF]
    c2 = cos[..., HALF:]
    s1 = sin[..., :HALF]
    s2 = sin[..., HALF:]
    dx1 = g1 * c1 + g2 * s2
    dx2 = g2 * c2 - g1 * s1
    return torch.cat([dx1, dx2], dim=-1).to(grad_output.dtype)


# =====================================================================
# 3. PYTORCH AUTOGRAD FUNCTION
# =====================================================================
class FastRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        # Supports both apply(q, k, cos, sin) and single tensor apply(x, cos, sin)
        if len(args) == 4:
            q, k, cos, sin = args
            is_pair = True
        elif len(args) == 3:
            q, cos, sin = args
            k = None
            is_pair = False
        else:
            raise ValueError(f"FastRoPEFn expects 3 or 4 arguments, got {len(args)}")

        ctx.is_pair = is_pair

        if getattr(cos, "ndim", 0) == 2:
            cos = cos.unsqueeze(0).unsqueeze(1)
            sin = sin.unsqueeze(0).unsqueeze(1)
        elif getattr(cos, "ndim", 0) == 3:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)

        if getattr(q, "is_cuda", False):
            if getattr(cos, "device", None) != q.device:
                cos = cos.to(q.device)
            if getattr(sin, "device", None) != q.device:
                sin = sin.to(q.device)
            if k is not None and getattr(k, "device", None) != q.device:
                k = k.to(q.device)

        if getattr(q, "ndim", 0) == 4 and getattr(cos, "ndim", 0) == 4 and q.shape[0] == 0 and cos.shape[0] != 0:
            cos = cos[:0]
            sin = sin[:0]

        is_cuda = (
            getattr(q, "is_cuda", False)
            and (k is None or getattr(k, "is_cuda", False))
            and getattr(cos, "is_cuda", False)
            and getattr(sin, "is_cuda", False)
            and getattr(q, "ndim", 0) == 4
            and (k is None or getattr(k, "ndim", 0) == 4)
        )

        ctx.save_for_backward(cos, sin)
        ctx.is_cuda = is_cuda

        if not is_cuda:
            if is_pair:
                return _cpu_rope_forward(q, cos, sin), _cpu_rope_forward(k, cos, sin)
            else:
                return _cpu_rope_forward(q, cos, sin)

        if is_pair:
            return _launch_rope_fwd(q, cos, sin), _launch_rope_fwd(k, cos, sin)
        else:
            return _launch_rope_fwd(q, cos, sin)

    @staticmethod
    def backward(ctx, *grad_outputs):
        cos, sin = ctx.saved_tensors

        if ctx.is_pair:
            grad_q, grad_k = grad_outputs
            need_q = ctx.needs_input_grad[0] and grad_q is not None
            need_k = ctx.needs_input_grad[1] and grad_k is not None

            if not getattr(ctx, "is_cuda", True):
                dq = _cpu_rope_backward(grad_q, cos, sin) if need_q else None
                dk = _cpu_rope_backward(grad_k, cos, sin) if need_k else None
                return dq, dk, None, None

            dq = _launch_rope_bwd(grad_q, cos, sin) if need_q else None
            dk = _launch_rope_bwd(grad_k, cos, sin) if need_k else None
            return dq, dk, None, None
        else:
            grad_x = grad_outputs[0]
            need_x = ctx.needs_input_grad[0] and grad_x is not None

            if not getattr(ctx, "is_cuda", True):
                dx = _cpu_rope_backward(grad_x, cos, sin) if need_x else None
                return dx, None, None

            dx = _launch_rope_bwd(grad_x, cos, sin) if need_x else None
            return dx, None, None


def fast_apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1, **kwargs):
    """
    Drop-in replacement for transformers.models.qwen2.modeling_qwen2.apply_rotary_pos_emb
    Processes both q and k in a single autograd node to halve autograd tape overhead.
    """
    if cos.ndim == 3:
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
    elif cos.ndim == 2:
        cos = cos.unsqueeze(0).unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(0).unsqueeze(unsqueeze_dim)

    return FastRoPEFn.apply(q, k, cos, sin)


def patch_qwen2_rope():
    """Patches apply_rotary_pos_emb in transformers Qwen2."""
    try:
        import transformers.models.qwen2.modeling_qwen2 as qwen2
        qwen2.apply_rotary_pos_emb = fast_apply_rotary_pos_emb
    except Exception:
        pass
