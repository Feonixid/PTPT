"""
Core layers for Progressive Trit-Plane Master-Free Training (PTPT).

Eliminates FP32/BF16 master weights and Adam optimizer states on ternary
backbone layers by representing weights as K=3 -> 2 -> 1 balanced-ternary
planes stored in a single int8 integer z in [-13, 13], updated via per-row
top-k sign-vote counters (int8 or packed 4-bit uint8).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def quantize_activations_int8(x: torch.Tensor) -> torch.Tensor:
    """Per-token absmax INT8 activation quantization (BitNet b1.58 style) with STE."""
    scale = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    x_q = (x * scale).round().clamp(-128, 127) / scale
    return x + (x_q - x).detach()


def decompose_balanced_ternary(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact balanced-ternary decomposition of z in [-13, 13]:
        z = 9 * t0 + 3 * t1 + t2,  with t0, t1, t2 in {-1, 0, +1}.
    """
    u = z.to(torch.int16) + 13
    t2 = (u % 3) - 1
    u1 = u // 3
    t1 = (u1 % 3) - 1
    t0 = ((u1 // 3) % 3) - 1
    return t0.to(torch.int8), t1.to(torch.int8), t2.to(torch.int8)


class _DiscreteLinearFn(torch.autograd.Function):
    """Autograd bridge that captures grad_W directly without FP32 master weights."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_eff: torch.Tensor, bias: torch.Tensor | None, layer):
        ctx.save_for_backward(x, w_eff)
        ctx.has_bias = bias is not None
        ctx.layer = layer
        return F.linear(x, w_eff, bias)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, w_eff = ctx.saved_tensors
        layer = ctx.layer
        dt = grad_output.dtype

        grad_x = grad_output @ w_eff.to(dt)
        go_2d = grad_output.reshape(-1, grad_output.shape[-1])
        x_2d = x.to(dt).reshape(-1, x.shape[-1])
        grad_w = (go_2d.t() @ x_2d).float()

        layer._pending_grad_w = grad_w if layer._pending_grad_w is None else (layer._pending_grad_w + grad_w)
        grad_bias = go_2d.sum(dim=0) if ctx.has_bias else None
        return grad_x, None, grad_bias, None


class BitLinearSTE(nn.Module):
    """Standard BitNet b1.58 baseline: FP32 master weights + absmean ternary STE."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = quantize_activations_int8(rms_norm(x))
        gamma = self.weight.abs().mean().clamp(min=1e-5)
        w_q = (self.weight / gamma).round().clamp(-1, 1) * gamma
        w_ste = self.weight + (w_q - self.weight).detach()
        return F.linear(x_q, w_ste, self.bias)


class ProgressiveTritPlaneLinear(nn.Module):
    """Base class for balanced-ternary layers with 27-entry LUT and plane annealing."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, num_planes: int = 3):
        super().__init__()
        assert num_planes in (1, 2, 3)
        self.in_features = in_features
        self.out_features = out_features
        self.num_planes = num_planes
        self.active_planes = num_planes

        init_std = 1.0 / math.sqrt(in_features)
        with torch.no_grad():
            tmp = torch.randn(out_features, in_features)
            if num_planes == 3:
                z_init = (tmp * 4.5).round().clamp(-13, 13).to(torch.int8)
                gamma_init = torch.full((out_features, 1), init_std * 2.0)
            elif num_planes == 2:
                z_init = (tmp * 1.5).round().clamp(-4, 4).to(torch.int8)
                gamma_init = torch.full((out_features, 1), init_std * 2.0)
            else:
                z_init = tmp.sign().to(torch.int8)
                gamma_init = torch.full((out_features, 1), init_std)

        self.register_buffer("z_int", z_init)
        self.register_buffer("gamma", gamma_init)
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

        self.beta1 = 1.0 if num_planes >= 2 else 0.0
        self.beta2 = 1.0 if num_planes == 3 else 0.0

        # Precompute 27-entry balanced-ternary lookup table
        lt0, lt1, lt2 = decompose_balanced_ternary(torch.arange(-13, 14, dtype=torch.int8))
        self.register_buffer("_lut_t0", lt0.float())
        self.register_buffer("_lut_t1", lt1.float())
        self.register_buffer("_lut_t2", lt2.float())
        self.register_buffer("_lut_3", self._lut_t0 + (self.beta1 / 3.0) * self._lut_t1 + (self.beta2 / 9.0) * self._lut_t2)

        self._pending_grad_w: torch.Tensor | None = None

    def _update_gamma(self, grad_w: torch.Tensor, lr: float):
        w_eff = self.get_effective_weight()
        w_unit = w_eff / self.gamma.clamp(min=1e-8)
        grad_gamma = (grad_w * w_unit).sum(dim=1, keepdim=True)
        gamma_rms = grad_gamma.abs().mean().clamp(min=1e-8)
        # Scale-invariant relative update (stable across layer widths)
        self.gamma.add_(-lr * 0.5 * self.gamma * (grad_gamma / gamma_rms).clamp(-3.0, 3.0))
        self.gamma.clamp_(min=1e-4, max=2.0)

    def get_effective_weight(self) -> torch.Tensor:
        if self.active_planes == 1:
            return self.gamma * self.z_int.to(self.gamma.dtype)
        if self.active_planes == 2:
            u = self.z_int.to(torch.int16) + 4
            t1 = (u % 3) - 1
            t0 = (u // 3) - 1
            return self.gamma * (t0.to(self.gamma.dtype) + (self.beta1 / 3.0) * t1.to(self.gamma.dtype))
        return self.gamma * self._lut_3[self.z_int.to(torch.int64) + 13].to(self.gamma.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = quantize_activations_int8(rms_norm(x))
        w_eff = self.get_effective_weight()
        return _DiscreteLinearFn.apply(x_q, w_eff, self.bias, self)


class PTPTTopKLinear(ProgressiveTritPlaneLinear):
    """
    PTPT-TopK: Progressive Balanced-Ternary (K=3 -> 2 -> 1) with
    int8 per-row top-k sign-vote counters (thresholds T = 4, 8, 16).
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False, num_planes: int = 3):
        super().__init__(in_features, out_features, bias=bias, num_planes=num_planes)
        self.register_buffer("votes", torch.zeros(out_features, in_features, dtype=torch.int8))

    @torch.no_grad()
    def set_annealing(self, beta1: float, beta2: float):
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        if self.active_planes == 3:
            self._lut_3.copy_(self._lut_t0 + (self.beta1 / 3.0) * self._lut_t1 + (self.beta2 / 9.0) * self._lut_t2)
            if self.beta2 <= 0.0:
                t0, t1, _ = decompose_balanced_ternary(self.z_int)
                self.z_int.copy_((3 * t0 + t1).to(torch.int8))
                self.votes.zero_()
                self.active_planes = 2
        if self.active_planes == 2 and self.beta1 <= 0.0:
            if self.z_int.abs().max() > 1:
                t0 = ((self.z_int.to(torch.int16) + 4) // 3) - 1
                self.z_int.copy_(t0.to(torch.int8))
            self.votes.zero_()
            self.active_planes = 1

    @torch.no_grad()
    def step_discrete(self, lr: float, top_k_frac: float = 0.25):
        if self._pending_grad_w is None:
            return
        grad_w = self._pending_grad_w
        self._pending_grad_w = None

        self._update_gamma(grad_w, lr)

        k = max(1, int(self.in_features * top_k_frac))
        _, idx = grad_w.abs().topk(k, dim=1)
        vote_dir = torch.zeros_like(self.votes)
        vote_dir.scatter_(1, idx, (-grad_w.gather(1, idx).sign()).to(torch.int8))

        thresh, max_z = (4, 13) if self.active_planes == 3 else ((8, 4) if self.active_planes == 2 else (16, 1))
        new_votes = (self.votes.to(torch.int16) + vote_dir.to(torch.int16)).clamp(-127, 127)
        pos_flip = new_votes >= thresh
        neg_flip = new_votes <= -thresh

        self.z_int.copy_((self.z_int.to(torch.int16) + pos_flip.to(torch.int16) - neg_flip.to(torch.int16)).clamp(-max_z, max_z).to(torch.int8))
        new_votes[pos_flip | neg_flip] = 0
        self.votes.copy_(new_votes.to(torch.int8))


class PTPT4BitLinear(ProgressiveTritPlaneLinear):
    """
    PTPT-4Bit: Progressive Balanced-Ternary (K=3 -> 2 -> 1) with
    true 4-bit nibble-packed vote counters (0.5 B/param, thresholds T = 4, 6, 7).
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False, num_planes: int = 3):
        super().__init__(in_features, out_features, bias=bias, num_planes=num_planes)
        assert in_features % 2 == 0, "in_features must be even for 4-bit nibble packing"
        self.register_buffer("votes_4bit", torch.full((out_features, in_features // 2), 0x88, dtype=torch.uint8))

    @torch.no_grad()
    def set_annealing(self, beta1: float, beta2: float):
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        if self.active_planes == 3:
            self._lut_3.copy_(self._lut_t0 + (self.beta1 / 3.0) * self._lut_t1 + (self.beta2 / 9.0) * self._lut_t2)
            if self.beta2 <= 0.0:
                t0, t1, _ = decompose_balanced_ternary(self.z_int)
                self.z_int.copy_((3 * t0 + t1).to(torch.int8))
                self.votes_4bit.fill_(0x88)
                self.active_planes = 2
        if self.active_planes == 2 and self.beta1 <= 0.0:
            if self.z_int.abs().max() > 1:
                t0 = ((self.z_int.to(torch.int16) + 4) // 3) - 1
                self.z_int.copy_(t0.to(torch.int8))
            self.votes_4bit.fill_(0x88)
            self.active_planes = 1

    @torch.no_grad()
    def step_discrete(self, lr: float, top_k_frac: float = 0.25):
        if self._pending_grad_w is None:
            return
        grad_w = self._pending_grad_w
        self._pending_grad_w = None

        self._update_gamma(grad_w, lr)

        eff_top_k = 0.125 if self.active_planes == 1 else top_k_frac
        k = max(1, int(self.in_features * eff_top_k))
        _, idx = grad_w.abs().topk(k, dim=1)
        vote_dir = torch.zeros((self.out_features, self.in_features), dtype=torch.int16, device=grad_w.device)
        vote_dir.scatter_(1, idx, (-grad_w.gather(1, idx).sign()).to(torch.int16))

        lo = (self.votes_4bit & 0x0F).to(torch.int16) - 8
        hi = ((self.votes_4bit >> 4) & 0x0F).to(torch.int16) - 8
        votes = torch.stack([lo, hi], dim=-1).reshape(self.out_features, self.in_features)

        thresh, max_z = (4, 13) if self.active_planes == 3 else ((6, 4) if self.active_planes == 2 else (7, 1))
        new_votes = (votes + vote_dir).clamp(-7, 7)
        pos_flip = new_votes >= thresh
        neg_flip = new_votes <= -thresh

        self.z_int.copy_((self.z_int.to(torch.int16) + pos_flip.to(torch.int16) - neg_flip.to(torch.int16)).clamp(-max_z, max_z).to(torch.int8))
        new_votes[pos_flip | neg_flip] = 0

        biased = (new_votes + 8).to(torch.uint8).view(self.out_features, self.in_features // 2, 2)
        self.votes_4bit.copy_(biased[:, :, 0] | (biased[:, :, 1] << 4))


class VoteCounterTernaryLinear(PTPTTopKLinear):
    """TBP-style single-plane (K=1) vote-counter baseline."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, threshold: int = 16):
        super().__init__(in_features, out_features, bias=bias, num_planes=1)
        self.threshold = threshold
