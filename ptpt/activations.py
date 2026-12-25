"""RMSNorm and INT8 activation quantization with optional fused Triton path."""

import torch

from .triton_ops import (
    HAS_TRITON,
    triton_norm_quant_backward,
    triton_norm_quant_forward,
)


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def quantize_activations_int8(x: torch.Tensor) -> torch.Tensor:
    """Per-token absmax INT8 quantization (BitNet b1.58) with STE."""
    scale = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    x_q = (x * scale).round().clamp(-128, 127) / scale
    return x + (x_q - x).detach()


class _FusedNormQuantFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float):
        out = triton_norm_quant_forward(x, eps)
        x2 = x.reshape(-1, x.shape[-1])
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        ctx.save_for_backward(x2)
        ctx.eps = float(eps)
        ctx.shape = x.shape
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x2,) = ctx.saved_tensors
        dx = triton_norm_quant_backward(grad_out, x2, ctx.eps)
        return dx.view(ctx.shape), None


def norm_quant_int8(
    x: torch.Tensor, eps: float = 1e-6, use_triton: bool = True
) -> torch.Tensor:
    """Differentiable RMSNorm + per-token INT8 activation quantization.

    Reference semantics (also used when Triton/CUDA is unavailable):

        x_norm = rms_norm(x.float())
        x_q = quantize_activations_int8(x_norm).to(x.dtype)

    The fused Triton forward computes RMSNorm, absmax and INT8 rounding in one
    pass over each token (always accumulating in fp32); its backward uses the
    exact RMSNorm Jacobian with the STE identity for quantization rounding.
    The PyTorch fallback also accumulates low-precision inputs in fp32 so the
    two paths agree to rounding-boundary equivalence even under bf16 autocast.
    """
    if HAS_TRITON and use_triton and x.is_cuda:
        return _FusedNormQuantFn.apply(x, eps)
    if x.dtype in (torch.float16, torch.bfloat16):
        y = quantize_activations_int8(rms_norm(x.float(), eps))
        return y.to(x.dtype)
    return quantize_activations_int8(rms_norm(x, eps))
