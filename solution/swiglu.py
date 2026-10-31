"""EXAMPLE: fused SwiGLU, silu(gate) * up, for the Qwen2 MLP, forward and backward in Triton.

It shows the whole path: a Triton kernel, a torch.autograd.Function around it, and a patch that
makes Soup's model call it. These kernels do not count as your own kernel, under any name: add your
own kernels next to them (keeping the example running is fine) or replace this file.
"""

import torch
import triton
import triton.language as tl

# Оптимальные параметры, найденные через автотюнинг на Kaggle T4:
# FWD: BLOCK: 4096, num_warps: 8, num_stages: 2
# BWD: BLOCK: 4096, num_warps: 8, num_stages: 3
BLOCK_FWD = 4096
NUM_WARPS_FWD = 8
NUM_STAGES_FWD = 2

BLOCK_BWD = 4096
NUM_WARPS_BWD = 8
NUM_STAGES_BWD = 3


@triton.jit
def example_swiglu_fwd_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    out = gate * tl.sigmoid(gate) * up
    tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def example_swiglu_bwd_kernel(grad_ptr, gate_ptr, up_ptr, dgate_ptr, dup_ptr, n_elements,
                              BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(gate)
    dup = grad * gate * sig
    dgate = grad * up * sig * (1.0 + gate * (1.0 - sig))
    tl.store(dgate_ptr + offsets, dgate.to(dgate_ptr.dtype.element_ty), mask=mask)
    tl.store(dup_ptr + offsets, dup.to(dup_ptr.dtype.element_ty), mask=mask)


class SwiGLU(torch.autograd.Function):
    """silu(gate) * up in one launch each way instead of three PyTorch ops."""

    @staticmethod
    def forward(ctx, gate, up):
        if not getattr(gate, "is_cuda", False) or not getattr(up, "is_cuda", False):
            # CPU fallback for testing / CPU environments
            if getattr(up, "device", None) != gate.device:
                up = up.to(gate.device)
            out = torch.nn.functional.silu(gate.float()) * up.float()
            ctx.save_for_backward(gate, up)
            ctx.is_cuda = False
            return out.to(gate.dtype)

        gate = gate.contiguous()
        up = up.to(gate.dtype).contiguous()
        out = torch.empty_like(gate)
        n = gate.numel()
        if n == 0:
            ctx.save_for_backward(gate, up)
            ctx.is_cuda = True
            return out

        grid = (triton.cdiv(n, BLOCK_FWD),)
        example_swiglu_fwd_kernel[grid](
            gate, up, out, n,
            BLOCK=BLOCK_FWD,
            num_warps=NUM_WARPS_FWD,
            num_stages=NUM_STAGES_FWD,
        )
        ctx.save_for_backward(gate, up)
        ctx.is_cuda = True
        return out

    @staticmethod
    def backward(ctx, grad):
        if not ctx.needs_input_grad[0] and not ctx.needs_input_grad[1]:
            return None, None

        gate, up = ctx.saved_tensors
        if not getattr(ctx, "is_cuda", True) or not getattr(grad, "is_cuda", False):
            # CPU backward via analytical derivatives matching the Triton kernel
            gate_f = gate.float()
            up_f = up.float()
            grad_f = grad.float()
            sig = torch.sigmoid(gate_f)
            dup = (grad_f * gate_f * sig).to(up.dtype) if ctx.needs_input_grad[1] else None
            dgate = (grad_f * up_f * sig * (1.0 + gate_f * (1.0 - sig))).to(gate.dtype) if ctx.needs_input_grad[0] else None
            return dgate, dup

        grad = grad.to(gate.dtype).contiguous()
        dgate = torch.empty_like(gate) if ctx.needs_input_grad[0] else None
        dup = torch.empty_like(up) if ctx.needs_input_grad[1] else None
        n = gate.numel()
        if n == 0 or (dgate is None and dup is None):
            return dgate, dup

        # Kernel computes both in one launch
        dgate_buf = dgate if dgate is not None else torch.empty_like(gate)
        dup_buf = dup if dup is not None else torch.empty_like(up)
        grid = (triton.cdiv(n, BLOCK_BWD),)
        example_swiglu_bwd_kernel[grid](
            grad, gate, up, dgate_buf, dup_buf, n,
            BLOCK=BLOCK_BWD,
            num_warps=NUM_WARPS_BWD,
            num_stages=NUM_STAGES_BWD,
        )
        return dgate, dup


def swiglu(gate, up):
    return SwiGLU.apply(gate, up)


def patch_qwen2_mlp():
    """Send Qwen2MLP.forward through the fused kernel. A class patch works before or after Soup
    builds the model: Python looks the method up on every call."""
    from transformers.models.qwen2 import modeling_qwen2

    original = modeling_qwen2.Qwen2MLP.forward

    def forward(self, x):
        act = getattr(getattr(self, "config", None), "hidden_act", "silu")
        if act != "silu" or not getattr(x, "is_cuda", False):
            return original(self, x)
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))

    modeling_qwen2.Qwen2MLP.forward = forward
