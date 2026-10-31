"""
Fused Rotary Position Embedding (RoPE) forward & backward in Triton.
Replaces HuggingFace apply_rotary_pos_emb in Qwen2.
Fuses Q and K into a single kernel launch to halve launch overhead.
"""
import torch
import triton
import triton.language as tl


# =====================================================================
# 1. FORWARD KERNEL (3D Hardware Grid (S, H_total, B))
# =====================================================================
@triton.jit
def _rope_fwd_kernel(
    q_ptr, k_ptr, cos_ptr, sin_ptr, out_q_ptr, out_k_ptr,
    stride_q_b, stride_q_h, stride_q_s, stride_q_d,
    stride_k_b, stride_k_h, stride_k_s, stride_k_d,
    stride_c_b, stride_c_s, stride_c_d,
    stride_oq_b, stride_oq_h, stride_oq_s, stride_oq_d,
    stride_ok_b, stride_ok_h, stride_ok_s, stride_ok_d,
    H_q: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    base_c = b * stride_c_b + s * stride_c_s

    cols = tl.arange(0, BLOCK_D)
    mask = cols < HALF

    # Load cos and sin for both halves
    c1 = tl.load(cos_ptr + base_c + cols * stride_c_d, mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(cos_ptr + base_c + (cols + HALF) * stride_c_d, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + base_c + cols * stride_c_d, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_ptr + base_c + (cols + HALF) * stride_c_d, mask=mask, other=0.0).to(tl.float32)

    if h < H_q:
        base_x = b * stride_q_b + h * stride_q_h + s * stride_q_s
        base_o = b * stride_oq_b + h * stride_oq_h + s * stride_oq_s
        x1 = tl.load(q_ptr + base_x + cols * stride_q_d, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(q_ptr + base_x + (cols + HALF) * stride_q_d, mask=mask, other=0.0).to(tl.float32)
        y1 = x1 * c1 - x2 * s1
        y2 = x2 * c2 + x1 * s2
        tl.store(out_q_ptr + base_o + cols * stride_oq_d, y1.to(out_q_ptr.dtype.element_ty), mask=mask)
        tl.store(out_q_ptr + base_o + (cols + HALF) * stride_oq_d, y2.to(out_q_ptr.dtype.element_ty), mask=mask)
    else:
        h_k = h - H_q
        base_x = b * stride_k_b + h_k * stride_k_h + s * stride_k_s
        base_o = b * stride_ok_b + h_k * stride_ok_h + s * stride_ok_s
        x1 = tl.load(k_ptr + base_x + cols * stride_k_d, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(k_ptr + base_x + (cols + HALF) * stride_k_d, mask=mask, other=0.0).to(tl.float32)
        y1 = x1 * c1 - x2 * s1
        y2 = x2 * c2 + x1 * s2
        tl.store(out_k_ptr + base_o + cols * stride_ok_d, y1.to(out_k_ptr.dtype.element_ty), mask=mask)
        tl.store(out_k_ptr + base_o + (cols + HALF) * stride_ok_d, y2.to(out_k_ptr.dtype.element_ty), mask=mask)


# =====================================================================
# 2. BACKWARD KERNEL (3D Hardware Grid (S, H_total, B))
# =====================================================================
@triton.jit
def _rope_bwd_kernel(
    gq_ptr, gk_ptr, cos_ptr, sin_ptr, dq_ptr, dk_ptr,
    stride_gq_b, stride_gq_h, stride_gq_s, stride_gq_d,
    stride_gk_b, stride_gk_h, stride_gk_s, stride_gk_d,
    stride_c_b, stride_c_s, stride_c_d,
    stride_dq_b, stride_dq_h, stride_dq_s, stride_dq_d,
    stride_dk_b, stride_dk_h, stride_dk_s, stride_dk_d,
    H_q: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    base_c = b * stride_c_b + s * stride_c_s

    cols = tl.arange(0, BLOCK_D)
    mask = cols < HALF

    c1 = tl.load(cos_ptr + base_c + cols * stride_c_d, mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(cos_ptr + base_c + (cols + HALF) * stride_c_d, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + base_c + cols * stride_c_d, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_ptr + base_c + (cols + HALF) * stride_c_d, mask=mask, other=0.0).to(tl.float32)

    if h < H_q:
        base_g = b * stride_gq_b + h * stride_gq_h + s * stride_gq_s
        base_d = b * stride_dq_b + h * stride_dq_h + s * stride_dq_s
        g1 = tl.load(gq_ptr + base_g + cols * stride_gq_d, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(gq_ptr + base_g + (cols + HALF) * stride_gq_d, mask=mask, other=0.0).to(tl.float32)
        dx1 = g1 * c1 + g2 * s2
        dx2 = g2 * c2 - g1 * s1
        tl.store(dq_ptr + base_d + cols * stride_dq_d, dx1.to(dq_ptr.dtype.element_ty), mask=mask)
        tl.store(dq_ptr + base_d + (cols + HALF) * stride_dq_d, dx2.to(dq_ptr.dtype.element_ty), mask=mask)
    else:
        h_k = h - H_q
        base_g = b * stride_gk_b + h_k * stride_gk_h + s * stride_gk_s
        base_d = b * stride_dk_b + h_k * stride_dk_h + s * stride_dk_s
        g1 = tl.load(gk_ptr + base_g + cols * stride_gk_d, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(gk_ptr + base_g + (cols + HALF) * stride_gk_d, mask=mask, other=0.0).to(tl.float32)
        dx1 = g1 * c1 + g2 * s2
        dx2 = g2 * c2 - g1 * s1
        tl.store(dk_ptr + base_d + cols * stride_dk_d, dx1.to(dk_ptr.dtype.element_ty), mask=mask)
        tl.store(dk_ptr + base_d + (cols + HALF) * stride_dk_d, dx2.to(dk_ptr.dtype.element_ty), mask=mask)


# Удобные атрибуты для совместимости
_rope_fwd_kernel.best_config = triton.Config({'BLOCK_D': 64}, num_warps=2, num_stages=2)
_rope_bwd_kernel.best_config = triton.Config({'BLOCK_D': 64}, num_warps=2, num_stages=2)


def _cos_sin_strides(cos):
    if cos.ndim == 4:
        stride_b = 0 if cos.shape[0] == 1 else cos.stride(0)
        stride_s = cos.stride(2)
        stride_d = cos.stride(3)
    elif cos.ndim == 3:
        stride_b = 0 if cos.shape[0] == 1 else cos.stride(0)
        stride_s = cos.stride(1)
        stride_d = cos.stride(2)
    elif cos.ndim == 2:
        stride_b = 0
        stride_s = cos.stride(0)
        stride_d = cos.stride(1)
    else:
        stride_b, stride_s, stride_d = 0, 0, 1
    return stride_b, stride_s, stride_d


def _launch_rope_pair_fwd(q, k, cos, sin):
    B, H_q, S, D = q.shape
    H_k = k.shape[1]
    HALF = D // 2
    block_d = triton.next_power_of_2(HALF)

    out_q = torch.empty_like(q)
    out_k = torch.empty_like(k)
    if B * (H_q + H_k) * S * D == 0:
        return out_q, out_k

    stride_c_b, stride_c_s, stride_c_d = _cos_sin_strides(cos)
    grid = (S, H_q + H_k, B)
    _rope_fwd_kernel[grid](
        q, k, cos, sin, out_q, out_k,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        stride_c_b, stride_c_s, stride_c_d,
        out_q.stride(0), out_q.stride(1), out_q.stride(2), out_q.stride(3),
        out_k.stride(0), out_k.stride(1), out_k.stride(2), out_k.stride(3),
        H_q=H_q, HALF=HALF, BLOCK_D=block_d,
        num_warps=2, num_stages=2,
    )
    return out_q, out_k


def _launch_rope_single_fwd(x, cos, sin):
    B, H, S, D = x.shape
    HALF = D // 2
    block_d = triton.next_power_of_2(HALF)

    out = torch.empty_like(x)
    if B * H * S * D == 0:
        return out

    stride_c_b, stride_c_s, stride_c_d = _cos_sin_strides(cos)
    grid = (S, H, B)
    _rope_fwd_kernel[grid](
        x, x, cos, sin, out, out,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        stride_c_b, stride_c_s, stride_c_d,
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        H_q=H, HALF=HALF, BLOCK_D=block_d,
        num_warps=2, num_stages=2,
    )
    return out


def _launch_rope_pair_bwd(gq, gk, cos, sin):
    B, H_q, S, D = gq.shape
    H_k = gk.shape[1]
    HALF = D // 2
    block_d = triton.next_power_of_2(HALF)

    dq = torch.empty_like(gq)
    dk = torch.empty_like(gk)
    if B * (H_q + H_k) * S * D == 0:
        return dq, dk

    stride_c_b, stride_c_s, stride_c_d = _cos_sin_strides(cos)
    grid = (S, H_q + H_k, B)
    _rope_bwd_kernel[grid](
        gq, gk, cos, sin, dq, dk,
        gq.stride(0), gq.stride(1), gq.stride(2), gq.stride(3),
        gk.stride(0), gk.stride(1), gk.stride(2), gk.stride(3),
        stride_c_b, stride_c_s, stride_c_d,
        dq.stride(0), dq.stride(1), dq.stride(2), dq.stride(3),
        dk.stride(0), dk.stride(1), dk.stride(2), dk.stride(3),
        H_q=H_q, HALF=HALF, BLOCK_D=block_d,
        num_warps=2, num_stages=2,
    )
    return dq, dk


def _launch_rope_single_bwd(gx, cos, sin):
    B, H, S, D = gx.shape
    HALF = D // 2
    block_d = triton.next_power_of_2(HALF)

    dx = torch.empty_like(gx)
    if B * H * S * D == 0:
        return dx

    stride_c_b, stride_c_s, stride_c_d = _cos_sin_strides(cos)
    grid = (S, H, B)
    _rope_bwd_kernel[grid](
        gx, gx, cos, sin, dx, dx,
        gx.stride(0), gx.stride(1), gx.stride(2), gx.stride(3),
        gx.stride(0), gx.stride(1), gx.stride(2), gx.stride(3),
        stride_c_b, stride_c_s, stride_c_d,
        dx.stride(0), dx.stride(1), dx.stride(2), dx.stride(3),
        dx.stride(0), dx.stride(1), dx.stride(2), dx.stride(3),
        H_q=H, HALF=HALF, BLOCK_D=block_d,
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
            if (
                q.shape[0] == k.shape[0]
                and q.shape[2] == k.shape[2]
                and q.shape[3] == k.shape[3]
                and q.dtype == k.dtype
            ):
                return _launch_rope_pair_fwd(q, k, cos, sin)
            else:
                return _launch_rope_single_fwd(q, cos, sin), _launch_rope_single_fwd(k, cos, sin)
        else:
            return _launch_rope_single_fwd(q, cos, sin)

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

            if (
                need_q and need_k
                and grad_q.shape[0] == grad_k.shape[0]
                and grad_q.shape[2] == grad_k.shape[2]
                and grad_q.shape[3] == grad_k.shape[3]
                and grad_q.dtype == grad_k.dtype
            ):
                dq, dk = _launch_rope_pair_bwd(grad_q, grad_k, cos, sin)
            else:
                dq = _launch_rope_single_bwd(grad_q, cos, sin) if need_q else None
                dk = _launch_rope_single_bwd(grad_k, cos, sin) if need_k else None
            return dq, dk, None, None
        else:
            grad_x = grad_outputs[0]
            need_x = ctx.needs_input_grad[0] and grad_x is not None

            if not getattr(ctx, "is_cuda", True):
                dx = _cpu_rope_backward(grad_x, cos, sin) if need_x else None
                return dx, None, None

            dx = _launch_rope_single_bwd(grad_x, cos, sin) if need_x else None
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
