"""PTPT v2 layers: progressive balanced-ternary K=3->2->1 with master-free updates.

Persistent training state per weight:
  * PTPTTopKLinear : int8 z in [-13,13] (1 B) + int8 vote counter (1 B)
  * PTPT4BitLinear : int8 z in [-13,13] (1 B) + two nibble-packed 4-bit
                     counters per uint8 (0.5 B)
  * per-row gamma (float32, negligible) and optional per-column gradient EMA.

The effective weight before K=1 collapse is
    W_eff = gamma * (t0 + beta1 * t1 / 3 + beta2 * t2 / 9)
with z = 9*t0 + 3*t1 + t2, t_i in {-1,0,+1}.  At beta2=0 the layer collapses
to z = 3*t0 + t1 in [-4,4] (K=2); at beta1=0 it collapses to z = t0 in
{-1,0,1} (K=1), matching plain 1.58-bit BitNet inference.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .activations import norm_quant_int8
from .triton_ops import (
    HAS_TRITON,
    triton_4bit_gamma_vote_step,
    triton_lut_decode,
    triton_topk_gamma_vote_step,
    triton_vcol_update,
)


def newton_schulz_ortho(
    g: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    blend: float = 1.0,
    eff_rank_thresh: float = 0.0,
    cached_alpha: float | None = None,
) -> tuple[torch.Tensor, float, float | None]:
    """Approximate the polar factor U V^T of a 2D gradient via quintic Newton-Schulz.

    Runs purely on the transient gradient matrix (zero extra persistent state,
    zero extra weight bits, unchanged inference). Uses bfloat16 Tensor Cores on
    CUDA for low overhead and returns ``(g_out, alpha_used, r_norm_or_none)``.

    When ``cached_alpha`` is provided, skips the Gram effective-rank GPU->CPU
    sync and reuses the cached gate weight (removing per-step sync overhead).
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    alpha = float(blend) if cached_alpha is None else float(cached_alpha)
    r_norm_out: float | None = None

    if eff_rank_thresh > 0.0 and cached_alpha is None:
        x = g.to(torch.bfloat16) if g.is_cuda else g.to(torch.float32)
        transposed = x.size(0) > x.size(1)
        if transposed:
            x = x.t().contiguous()
        norm = x.float().norm().clamp(min=eps).to(x.dtype)
        x0 = x / norm
        A0 = x0 @ x0.t()
        a0_sq = float(A0.float().square().sum().item())
        r_eff = 1.0 / max(a0_sq, eps)
        r_norm_out = r_eff / float(max(1, x0.size(0)))
        gate = max(0.0, min(1.0, 1.0 - r_norm_out / float(eff_rank_thresh)))
        alpha = float(blend) * gate
        if alpha <= 1e-4:
            return g.to(torch.float32).contiguous(), 0.0, r_norm_out
        x = x0
        for i in range(int(steps)):
            A = A0 if i == 0 else (x @ x.t())
            B = b * A + c * (A @ A)
            x = a * x + B @ x
    else:
        if alpha <= 1e-4:
            return g.to(torch.float32).contiguous(), 0.0, None
        x = g.to(torch.bfloat16) if g.is_cuda else g.to(torch.float32)
        transposed = x.size(0) > x.size(1)
        if transposed:
            x = x.t().contiguous()
        norm = x.float().norm().clamp(min=eps).to(x.dtype)
        x0 = x / norm
        x = x0
        for _ in range(int(steps)):
            A = x @ x.t()
            B = b * A + c * (A @ A)
            x = a * x + B @ x

    if alpha < 1.0:
        x_f = x.float()
        x_f = x_f / x_f.norm().clamp(min=eps)
        x0_f = x0.float()
        x_out = (1.0 - alpha) * x0_f + alpha * x_f
    else:
        x_out = x.float()

    if transposed:
        x_out = x_out.t()
    return x_out.contiguous(), alpha, r_norm_out


def decompose_balanced_ternary(
    z: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact bijection z in [-13,13] <-> (t0,t1,t2) in {-1,0,+1}^3.

    z = 9*t0 + 3*t1 + t2.
    """
    u = z.to(torch.int16) + 13
    t2 = (u % 3) - 1
    u1 = u // 3
    t1 = (u1 % 3) - 1
    t0 = ((u1 // 3) % 3) - 1
    return t0.to(torch.int8), t1.to(torch.int8), t2.to(torch.int8)


class _PTPTLinearFn(torch.autograd.Function):
    """Autograd bridge that recomputes W_eff in backward (no saved weight copy)."""

    @staticmethod
    def forward(ctx, x_q: torch.Tensor, layer: "PTPTTopKLinear"):
        ctx.save_for_backward(x_q)
        ctx.layer = layer
        w_eff = layer.get_effective_weight(out_dtype=x_q.dtype)
        return F.linear(x_q, w_eff, None)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x_q,) = ctx.saved_tensors
        layer = ctx.layer

        # Error to input uses the pre-update effective weights.
        w_eff = layer.get_effective_weight(out_dtype=grad_output.dtype)
        grad_x = grad_output @ w_eff

        go2 = grad_output.reshape(-1, grad_output.shape[-1])
        x2 = x_q if x_q.dtype == grad_output.dtype else x_q.to(grad_output.dtype)
        x2 = x2.reshape(-1, x2.shape[-1])
        grad_w = (go2.t() @ x2).to(torch.float32)

        layer._observe_activations(x2)
        layer._accumulate_grad(grad_w)
        return grad_x, None


class _PTPTBase(nn.Module):
    """Shared balanced-ternary plane mechanics and master-free scale handling."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_planes: int = 3,
        top_k_frac: float = 0.25,
        use_triton: bool = True,
        update_in_backward: bool = True,
        n_bisect: int = 12,
        use_col_scale: bool = False,
        calr: bool = False,
        calr_gate: float = 0.0,
        fs_rank: int = 0,
        movable_only: bool = False,
        thresh_enter_scale: float = 1.0,
        thresh_exit_scale: float = 1.0,
        curv_thresh: bool = False,
        curv_alpha: float = 0.5,
        urgency: bool = False,
        urgency_eta: float = 0.5,
        pzdr: bool = False,
        ortho_steps: int = 0,
        ortho_blend: float = 1.0,
        ortho_eff_rank_thresh: float = 0.0,
        ortho_pre_vcol: bool = False,
        ortho_gate_every: int = 1,
    ):
        super().__init__()
        if num_planes not in (1, 2, 3):
            raise ValueError("num_planes must be 1, 2, or 3")
        self.fs_rank = int(fs_rank)
        if self.fs_rank < 0 or self.fs_rank > 8:
            raise ValueError("fs_rank must be in [0, 8]")
        self.movable_only = bool(movable_only)
        self.thresh_enter_scale = float(thresh_enter_scale)
        self.thresh_exit_scale = float(thresh_exit_scale)
        if not (0.25 <= self.thresh_enter_scale <= 4.0):
            raise ValueError("thresh_enter_scale must be in [0.25, 4]")
        if not (0.25 <= self.thresh_exit_scale <= 4.0):
            raise ValueError("thresh_exit_scale must be in [0.25, 4]")
        # Optional curvature-aware per-column vote thresholds.  For a one-trit
        # step on output row r, column j the second-order loss cost is
        #   0.5 * H_jj * (gamma_r * col_scale_j)^2,
        # with diagonal curvature H_jj = E[x_j^2] (the input energy of column j)
        # for a linear layer.  Standard PTPT standardizes the vote score by the
        # column gradient RMS, so every column needs the same vote count to flip
        # even though a high-curvature column's flip costs more.  curv_thresh
        # scales column j's flip threshold by
        #   clamp(e_j / mean(e), 1/16, 16) ** curv_alpha,
        # where e_j is an EMA of mean-square int8 input activation (master-free:
        # one float per input column, recomputed from data, no persistent state).
        # curv_alpha=0 reproduces baseline PTPT exactly.
        self.curv_thresh = bool(curv_thresh)
        self.curv_alpha = float(curv_alpha)
        if not (0.0 <= self.curv_alpha <= 1.0):
            raise ValueError("curv_alpha must be in [0, 1]")
        # Optional counter-alignment-weighted top-k selection (PTPT-Urgency).
        # A weight whose existing vote counter already agrees with the current
        # gradient vote direction is closer to a flip than an opposed one at
        # equal gradient magnitude.  Score = |g| * inv_c * f where
        #   f = clamp(1 + urgency_eta * clamp(votes / T, -1, 1) * (-sign(g)), 0, 2).
        # Uses the existing int8 counter only; eta=0 reproduces baseline PTPT.
        self.urgency = bool(urgency)
        self.urgency_eta = float(urgency_eta)
        if not (0.0 <= self.urgency_eta <= 1.0):
            raise ValueError("urgency_eta must be in [0, 1]")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.num_planes = int(num_planes)
        self.active_planes = int(num_planes)
        self.top_k_frac = float(top_k_frac)
        self.use_triton = bool(use_triton)
        self.update_in_backward = bool(update_in_backward)
        self.n_bisect = int(n_bisect)
        # Optional bilinear scaling W = gamma[:, None] * Z * col_scale[None, :].
        # Column scales are learned master-free and normalized to RMS 1 (their
        # global scale is absorbed into per-row gamma), so the inference cost is
        # a tiny vector rather than another weight matrix.
        self.use_col_scale = bool(use_col_scale)
        if self.use_col_scale:
            self.register_buffer("col_scale", torch.ones(self.in_features, dtype=torch.float32))
        # Optional PTPT-CALR: at K=1, decode the existing vote counter as a
        # bounded fractional unit weight for training only.  No new buffer.
        self.calr = bool(calr)
        self.calr_gate = float(calr_gate)
        if not (0.0 <= self.calr_gate < 1.0):
            raise ValueError("calr_gate must be in [0, 1)")
        # Optional polarized-zero direct reversal (PTPT-PZDR) for K=1.
        self.pzdr = bool(pzdr)
        if self.pzdr and (self.calr or self.fs_rank > 0):
            raise ValueError("pzdr is not compatible with calr or factorized scales")
        self.ortho_steps = int(ortho_steps)
        if self.ortho_steps < 0 or self.ortho_steps > 10:
            raise ValueError("ortho_steps must be in [0, 10]")
        self.ortho_blend = float(ortho_blend)
        if not (0.0 < self.ortho_blend <= 1.0):
            raise ValueError("ortho_blend must be in (0, 1]")
        self.ortho_eff_rank_thresh = float(ortho_eff_rank_thresh)
        if not (0.0 <= self.ortho_eff_rank_thresh <= 1.0):
            raise ValueError("ortho_eff_rank_thresh must be in [0, 1]")
        self.ortho_pre_vcol = bool(ortho_pre_vcol)
        self.ortho_gate_every = int(ortho_gate_every)
        if self.ortho_gate_every < 1:
            raise ValueError("ortho_gate_every must be >= 1")
        self._ortho_step_idx = 0
        self._ortho_cached_alpha: float | None = None
        self._ortho_last_r_norm: float | None = None
        # Optional factorized positive side scales (PTPT-FS):
        #   s_ij = exp(clamp((U V^T)_ij, -0.75, 0.75)),  U: out x R, V: in x R
        # The ternary core Z stays { -1, 0, +1 } and is updated master-free; U,V
        # are tiny continuous side parameters updated by AdamW.  Their storage
        # overhead is reported explicitly as aux_scale_bits_per_param.
        if self.fs_rank > 0:
            # Use a private generator so enabling PTPT-FS does not shift the
            # global RNG stream for the ternary core / embeddings; this keeps
            # ablation initializations matched to the non-FS baseline.
            g_fs = torch.Generator(device="cpu")
            g_fs.manual_seed(
                (1000003 + 97 * self.out_features + 31 * self.in_features + 7 * self.fs_rank)
                % (2**63 - 1)
            )
            self.fs_u = nn.Parameter(
                torch.randn(self.out_features, self.fs_rank, generator=g_fs) * 0.02
            )
            self.fs_v = nn.Parameter(
                torch.randn(self.in_features, self.fs_rank, generator=g_fs) * 0.02
            )
        else:
            self.fs_u = None
            self.fs_v = None
        # Optional K=1 vote-threshold override (set by the trainer each step).
        self.k1_threshold: float | None = None

        init_std = 1.0 / (self.in_features**0.5)
        with torch.no_grad():
            tmp = torch.randn(self.out_features, self.in_features)
            if num_planes == 3:
                z_init = (tmp * 4.5).round().clamp(-13, 13).to(torch.int8)
                gamma_init = torch.full((self.out_features, 1), init_std * 2.0)
            elif num_planes == 2:
                z_init = (tmp * 1.5).round().clamp(-4, 4).to(torch.int8)
                gamma_init = torch.full((self.out_features, 1), init_std * 2.0)
            else:
                z_init = tmp.sign().to(torch.int8)
                gamma_init = torch.full((self.out_features, 1), init_std)

        self.register_buffer("z_int", z_init)
        self.register_buffer("gamma", gamma_init)
        self.register_buffer("v_col", torch.zeros(self.in_features, dtype=torch.float32))
        self.register_buffer("v_col_bc", torch.zeros((), dtype=torch.float32))
        # Per-column input-activation energy EMA for curvature-aware thresholds.
        # Scratch (non-persistent): recomputed from data, not part of the model.
        self.register_buffer(
            "_act_energy", torch.ones(self.in_features, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "_act_energy_bc", torch.zeros((), dtype=torch.float32), persistent=False
        )
        # Per-column threshold multiplier passed to the fused Triton kernel
        # (ones when curvature thresholds are disabled).
        self.register_buffer(
            "_thr_scale_buf",
            torch.ones(self.in_features, dtype=torch.float32),
            persistent=False,
        )
        self._act_steps = 0
        self._v_col_steps = 0
        # Non-persistent scratch buffers for fused Triton updates.
        self.register_buffer(
            "_grad_gamma_buf",
            torch.empty(self.out_features, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_inv_c_buf",
            torch.zeros(self.in_features, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_v_col_partial",
            torch.empty(
                ((self.out_features + 31) // 32) * self.in_features,
                dtype=torch.float32,
            ),
            persistent=False,
        )
        # Online first-order sensitivity of losing the second trit plane
        # (used only when ptpt_protect_frac > 0).  Not persistent state.
        self.register_buffer(
            "_sens_ema", torch.zeros((), dtype=torch.float32), persistent=False
        )
        # Flip accounting for diagnostics and the closed-loop thermostat.
        # _flip_tmp is written per-row by the fused Triton kernels.
        self.register_buffer(
            "_flip_tmp", torch.zeros(self.out_features, dtype=torch.int32), persistent=False
        )
        self.register_buffer("_flip_total", torch.zeros((), dtype=torch.int64), persistent=False)
        self.register_buffer("_flip_window", torch.zeros((), dtype=torch.int64), persistent=False)
        # PZDR transition counters (non-persistent scratch + Python totals).
        self.register_buffer(
            "_pzdr_rev_tmp", torch.zeros(self.out_features, dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "_pzdr_disarm_tmp", torch.zeros(self.out_features, dtype=torch.int32), persistent=False
        )
        self._pzdr_rev_total = 0
        self._pzdr_disarm_total = 0
        self._update_steps = 0
        self.protect_planes = False
        self.track_sensitivity = False

        vals = torch.arange(-13, 14, dtype=torch.int16)
        lt0, lt1, lt2 = decompose_balanced_ternary(vals)
        self.register_buffer("_lut_t0", lt0.to(torch.float32))
        self.register_buffer("_lut_t1", lt1.to(torch.float32))
        self.register_buffer("_lut_t2", lt2.to(torch.float32))

        self.beta1 = 1.0 if num_planes >= 2 else 0.0
        self.beta2 = 1.0 if num_planes == 3 else 0.0
        lut3 = self._lut_t0 + (self.beta1 / 3.0) * self._lut_t1 + (self.beta2 / 9.0) * self._lut_t2
        self.register_buffer("_lut_3", lut3.clone())

        self._step_lr: float | None = None
        self._pending_grad_w: torch.Tensor | None = None

    # ------------------------------------------------------------------ decode
    def _triton_ok(self) -> bool:
        return bool(HAS_TRITON and self.use_triton and self.z_int.is_cuda)

    def _calr_active(self) -> bool:
        """CALR is defined only for the final K=1 ternary code."""
        return bool(self.calr and self.active_planes == 1)

    def _calr_votes(self) -> torch.Tensor:
        """Signed vote counter as an int/float matrix (subclass hook)."""
        raise NotImplementedError

    @torch.no_grad()
    def _calr_unit_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Bounded counter-as-latent-residual code q in [-1, 1].

        With gate g in [0, 1):
          q = clip(z + sign(v) * max(0, |v|/T - g) / (1 - g), -1, 1).
        g=0 is the full CALR rule q=clip(z + votes/T, -1, 1).  The gate
        suppresses noisy counter residuals away from the flip boundary while
        keeping q continuous across every discrete K=1 transition:
        at |v|=T the ramp reaches +/-1 and matches the post-flip state z.
        It uses only the existing ternary code and vote counter (zero extra
        persistent state).
        """
        thresh, _ = self._thresholds()
        t = float(max(1, int(thresh)))
        z = self.z_int.to(torch.float32)
        votes = self._calr_votes().to(torch.float32)
        if self.calr_gate <= 0.0:
            residual = votes / t
        else:
            frac = (votes.abs() / t - self.calr_gate) / (1.0 - self.calr_gate)
            residual = votes.sign() * frac.clamp(min=0.0)
        return (z + residual).clamp(-1.0, 1.0).to(dtype)

    def _unit_weight(
        self,
        dtype: torch.dtype = torch.float32,
        *,
        include_calr: bool = False,
    ) -> torch.Tensor:
        """Decode z_int into the per-row unit weight (before multiplying by gamma).

        ``include_calr=True`` substitutes the bounded training residual code q
        when CALR is active at K=1.  Inference callers keep the default False
        so deployed weights remain exactly gamma * col_scale * z.
        """
        z = self.z_int
        if include_calr and self._calr_active():
            return self._calr_unit_weight(dtype=dtype)
        if self.active_planes == 1:
            # PZDR armed zeros use training-only codes +/-2 and decode as 0;
            # baseline K=1 only ever holds {-1, 0, +1}, so this is a no-op there.
            z_eff = torch.where(z.abs() > 1, torch.zeros_like(z), z)
            return z_eff.to(dtype)
        if self.active_planes == 2:
            u = z.to(torch.int16) + 4
            t1 = (u % 3) - 1
            t0 = (u // 3) - 1
            return t0.to(dtype) + (self.beta1 / 3.0) * t1.to(dtype)
        return self._lut_3[z.to(torch.int64) + 13].to(dtype)

    def _fs_scale(self) -> torch.Tensor | None:
        """Dense positive multiplicative side scale exp(clamp(U V^T))."""
        if self.fs_rank <= 0:
            return None
        a = (self.fs_u.float() @ self.fs_v.float().t()).clamp(-0.75, 0.75)
        return torch.exp(a)

    def get_effective_weight(
        self,
        out_dtype: torch.dtype | None = None,
        *,
        for_training: bool | None = None,
    ) -> torch.Tensor:
        """Decode the linear-layer weight.

        When CALR is enabled at K=1, training-mode calls (the default follows
        ``self.training``) use the bounded residual code q; evaluation calls
        use only z, matching exact 1.585-bit deployment.
        """
        out_dtype = out_dtype or self.gamma.dtype
        use_calr = self._calr_active() and (
            bool(self.training) if for_training is None else bool(for_training)
        )
        if self._triton_ok() and not use_calr:
            w = triton_lut_decode(
                self.z_int,
                self._lut_3,
                self.gamma,
                self.active_planes,
                self.beta1,
                out_dtype,
            )
        else:
            w_unit = self._unit_weight(dtype=torch.float32, include_calr=use_calr)
            w = (self.gamma * w_unit).to(out_dtype)
        if self.fs_rank > 0:
            w = (w * self._fs_scale().to(out_dtype)).to(out_dtype)
        if self.use_col_scale:
            w = (w * self.col_scale.to(out_dtype)).to(out_dtype)
        return w

    # ----------------------------------------------------------------- anneal
    def _reset_votes(self) -> None:
        raise NotImplementedError

    @torch.no_grad()
    def set_annealing(self, beta1: float, beta2: float) -> None:
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        if self.active_planes == 3:
            self._lut_3.copy_(
                self._lut_t0
                + (self.beta1 / 3.0) * self._lut_t1
                + (self.beta2 / 9.0) * self._lut_t2
            )
            if self.beta2 <= 0.0:
                t0, t1, _ = decompose_balanced_ternary(self.z_int)
                # K=3 -> K=2: drop the finest trit (t2), keep 3*t0 + t1 in [-4,4].
                self.z_int.copy_((3 * t0 + t1).to(torch.int8))
                self._reset_votes()
                self._flip_window.zero_()
                self.active_planes = 2

        if self.active_planes == 2 and self.beta1 <= 0.0:
            # K=2 -> K=1: keep the leading trit t0 of z = 3*t0 + t1.
            # Always remap: even z in {-1,0,1} can have t0=0 (e.g. z=1 -> 0).
            u = self.z_int.to(torch.int16) + 4
            t0 = (u // 3) - 1
            self.z_int.copy_(t0.to(torch.int8))
            self._reset_votes()
            self._flip_window.zero_()
            self.active_planes = 1

    # ------------------------------------------------------------- step hooks
    def begin_step(self, lr: float | None = None, progress: float | None = None) -> None:
        if lr is not None:
            self._step_lr = float(lr)

    def _accumulate_grad(self, grad_w: torch.Tensor) -> None:
        grad_w = grad_w.to(torch.float32)
        if self.update_in_backward:
            if self._step_lr is None:
                raise RuntimeError("begin_step(lr) must be called before forward/backward")
            self._apply_update(grad_w, self._step_lr)
        else:
            if self._pending_grad_w is None:
                self._pending_grad_w = grad_w
            else:
                self._pending_grad_w.add_(grad_w)

    @torch.no_grad()
    def finish_step(self) -> bool:
        """Apply a deferred update (no-op if updates run in backward)."""
        if self.update_in_backward or self._pending_grad_w is None:
            return False
        grad_w = self._pending_grad_w
        self._pending_grad_w = None
        if self._step_lr is None:
            raise RuntimeError("begin_step(lr) must be called before finish_step()")
        self._apply_update(grad_w, self._step_lr)
        return True

    @torch.no_grad()
    def step_discrete(self, lr: float | None = None, top_k_frac: float | None = None) -> bool:
        """Legacy convenience: apply the pending gradient immediately."""
        if self._pending_grad_w is None:
            return False
        grad_w = self._pending_grad_w
        self._pending_grad_w = None
        use_lr = self._step_lr if lr is None else float(lr)
        if use_lr is None:
            raise RuntimeError("lr must be provided or set with begin_step()")
        old_frac = self.top_k_frac
        if top_k_frac is not None:
            self.top_k_frac = float(top_k_frac)
        try:
            self._apply_update(grad_w, use_lr)
        finally:
            self.top_k_frac = old_frac
        return True

    # ------------------------------------------------------------- references
    def _update_gamma_torch(self, grad_w: torch.Tensor, lr: float) -> None:
        w_unit = self._unit_weight(dtype=torch.float32, include_calr=True)
        grad_gamma = (grad_w * w_unit).sum(dim=1, keepdim=True)
        gamma_rms = grad_gamma.abs().mean().clamp(min=1e-8)
        step = (grad_gamma / gamma_rms).clamp(-3.0, 3.0)
        self.gamma.add_(-lr * 0.5 * self.gamma * step)
        self.gamma.clamp_(min=1e-4, max=2.0)

    @torch.no_grad()
    def _snapshot_for_col_scale(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Capture pre-update gamma and unit weight for the column-scale gradient."""
        if not self.use_col_scale:
            return None
        return (
            self.gamma.to(torch.float32).clone(),
            self._unit_weight(dtype=torch.float32, include_calr=True).clone(),
        )

    @torch.no_grad()
    def _update_col_scale(
        self,
        grad_w: torch.Tensor,
        lr: float,
        snapshot: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> None:
        """Master-free update of per-input-column scales.

        dL/dc_j = sum_r G_rj * gamma_r * w_unit_rj, using the pre-update weight
        and gamma.  The update is RMS-normalized across columns, then the
        column vector is renormalized to RMS 1 and the removed scalar is folded
        into gamma so the effective weight is unchanged by the renormalization.
        """
        if snapshot is None:
            return
        old_gamma, old_unit = snapshot
        grad_c = (grad_w.to(torch.float32) * old_gamma * old_unit).sum(dim=0)
        c_rms = grad_c.abs().mean().clamp(min=1e-8)
        step = (grad_c / c_rms).clamp(-3.0, 3.0)
        new_c = (
            self.col_scale.to(torch.float32)
            * (1.0 - float(lr) * 0.5 * step)
        ).clamp(0.25, 4.0)
        s = new_c.square().mean().sqrt().clamp(min=1e-8)
        self.col_scale.copy_((new_c / s).to(self.col_scale.dtype))
        self.gamma.mul_(s.to(self.gamma.dtype))

    def _update_v_col(self, grad_w: torch.Tensor) -> torch.Tensor:
        """Update the column gradient RMS EMA and return inverse RMS (fp32)."""
        self._v_col_steps += 1
        bc = float(1.0 - 0.99 ** self._v_col_steps)
        if self._triton_ok():
            triton_vcol_update(
                grad_w,
                self.v_col,
                self._inv_c_buf,
                self._v_col_partial,
                bc,
            )
            self.v_col_bc.fill_(bc)
            return self._inv_c_buf
        mean_sq = grad_w.float().square().mean(dim=0)
        self.v_col.mul_(0.99).add_(mean_sq, alpha=0.01)
        self.v_col_bc.fill_(bc)
        return (self.v_col / bc).clamp(min=1e-16).rsqrt()

    @torch.no_grad()
    def _observe_activations(self, x: torch.Tensor) -> None:
        """EMA of the per-column mean-square int8 activation (curvature proxy).

        For a linear layer the diagonal loss curvature of weight ``(r, j)`` is
        proportional to the input energy of column ``j``: a one-trit step costs
        ``~0.5 * H_jj * (gamma_r * col_scale_j)^2`` at second order, so the
        evidence needed before a flip is column dependent.  Only a vector of
        ``in_features`` floats is kept (no per-weight state) and it is
        recomputed from data, not persisted.
        """
        if not self.curv_thresh:
            return
        xf = x.to(torch.float32)
        if xf.dim() != 2:
            xf = xf.reshape(-1, xf.shape[-1])
        e = xf.square().mean(dim=0)
        beta = 0.9
        self._act_steps += 1
        self._act_energy.mul_(beta).add_(e, alpha=1.0 - beta)
        self._act_energy_bc.fill_(1.0 - beta ** self._act_steps)

    @torch.no_grad()
    def _curv_scale_vec(self) -> torch.Tensor | None:
        """Per-column threshold multiplier from activation-energy curvature.

        Returns None when curvature thresholds are disabled; otherwise a
        float32 vector of length ``in_features`` equal to
        ``clamp(e_j / mean(e), 1/16, 16) ** curv_alpha`` where ``e_j`` is the
        EMA mean-square int8 activation of column j.  Before the first
        observation every column gets multiplier 1.
        """
        if not self.curv_thresh:
            return None
        if self._act_steps == 0:
            return torch.ones(
                self.in_features, dtype=torch.float32, device=self._act_energy.device
            )
        e = (self._act_energy / self._act_energy_bc.clamp(min=1e-8)).clamp(min=1e-12)
        ratio = (e / e.mean().clamp(min=1e-12)).clamp(1.0 / 16.0, 16.0)
        return ratio.pow(self.curv_alpha)

    def _vote_thresholds(self, thresh: int, max_counter: int):
        """(enter, exit) flip thresholds: scalar ints or per-column tensors."""
        t_enter, t_exit = self._scaled_vote_thresholds(thresh, max_counter)
        s = self._curv_scale_vec()
        if s is None:
            return t_enter, t_exit
        ent = torch.floor(s * float(t_enter) + 0.5).clamp(1.0, float(max_counter))
        ext = torch.floor(s * float(t_exit) + 0.5).clamp(1.0, float(max_counter))
        return ent.unsqueeze(0), ext.unsqueeze(0)

    @torch.no_grad()
    def _update_sensitivity(self, grad_w: torch.Tensor) -> None:
        """EMA of a first-order bound on the loss impact of dropping t1.

        At the K=2->1 collapse the finer plane contributes gamma * t1 / 3 to
        the effective weight.  Sum_c |G_rc * gamma_r * t1_rc / 3| is a cheap
        layer-level sensitivity score for ranking which layers should retain
        that plane under a heterogeneous plane budget.
        """
        if self.active_planes < 2:
            return
        if self.active_planes == 2:
            t1 = ((self.z_int.to(torch.int16) + 4) % 3) - 1
        else:
            t1 = (((self.z_int.to(torch.int16) + 13) // 3) % 3) - 1
        delta_mag = (
            t1.to(torch.float32).abs()
            * ((float(self.beta1) / 3.0) * self.gamma.to(torch.float32))
        )
        score = (grad_w.abs() * delta_mag).sum()
        self._sens_ema.mul_(0.95).add_(score, alpha=0.05)

    def _selection_scores(
        self, grad_w: torch.Tensor, inv_c: torch.Tensor, thresh: int
    ) -> torch.Tensor:
        """Top-k selection scores, optionally weighted by counter alignment."""
        scores = grad_w.abs() * inv_c.unsqueeze(0)
        if self.urgency and self.urgency_eta > 0.0:
            t_ref = float(max(1, int(thresh)))
            dir_f = -grad_w.sign().to(torch.float32)
            u = (self.votes.to(torch.float32) / t_ref).clamp(-1.0, 1.0)
            factor = (1.0 + self.urgency_eta * u * dir_f).clamp(0.0, 2.0)
            scores = scores * factor
        return scores

    @staticmethod
    def _topk_indices(scores: torch.Tensor, k: int) -> torch.Tensor:
        # Stable descending sort gives deterministic lowest-column tie-breaking.
        return torch.argsort(scores, dim=1, descending=True, stable=True)[:, :k]

    def _scaled_vote_thresholds(self, thresh: int, max_counter: int) -> tuple[int, int]:
        """Return (enter, exit) integer thresholds for the current state.

        K=1 splits the threshold by transition type: 0 -> +/-1 uses `enter`
        and +/-1 -> 0 uses `exit`.  With both scales 1.0 this is exactly the
        legacy single threshold.  Coarser planes use one symmetric threshold.
        """
        if self.active_planes != 1:
            t = max(1, min(int(max_counter), int(thresh)))
            return t, t
        ent = int(round(float(thresh) * self.thresh_enter_scale))
        ext = int(round(float(thresh) * self.thresh_exit_scale))
        return (
            max(1, min(int(max_counter), ent)),
            max(1, min(int(max_counter), ext)),
        )

    @torch.no_grad()
    def _record_flips_torch(self, n_flips: torch.Tensor) -> None:
        n = n_flips.to(torch.int64)
        self._flip_total.add_(n)
        self._flip_window.add_(n)
        self._update_steps += 1

    @torch.no_grad()
    def _record_flips_triton(self) -> None:
        n = self._flip_tmp.sum().to(torch.int64)
        self._flip_total.add_(n)
        self._flip_window.add_(n)
        if self.pzdr:
            self._pzdr_rev_total += int(self._pzdr_rev_tmp.sum().item())
            self._pzdr_disarm_total += int(self._pzdr_disarm_tmp.sum().item())
        self._update_steps += 1

    @torch.no_grad()
    def consume_flip_window(self) -> int:
        """Read and reset the flip counter accumulated since the last call."""
        val = int(self._flip_window.item())
        self._flip_window.zero_()
        return val

    def _movable_mask(self, grad_w: torch.Tensor, z: torch.Tensor, max_z: int) -> torch.Tensor:
        """Weights whose ternary state can move in the vote direction."""
        if self.pzdr:
            # Armed zeros behave like neutral zero for support rules.
            z = torch.where(z.abs() > 1, torch.zeros_like(z), z)
        return ((grad_w > 0.0) & (z > -int(max_z))) | (
            (grad_w < 0.0) & (z < int(max_z))
        )

    def _pzdr_transition(
        self,
        new_votes: torch.Tensor,
        z_old: torch.Tensor,
        t_enter,
        t_exit,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Polarized-zero direct-reversal transition at K=1 (PyTorch reference).

        State codes in ``z``: ``-1, 0, +1`` are the deployed ternary states;
        ``+2`` is an armed zero ``0+`` (a ``-1`` erased by positive votes) and
        ``-2`` is an armed zero ``0-`` (a ``+1`` erased by negative votes).
        Armed zeros decode to weight 0.  On the next selected vote an armed
        zero either commits a direct reversal to the sign that erased it
        (concordant vote, resetting the counter) or disarms to a neutral zero
        keeping that opposing vote in the counter.
        """
        dev = z_old.device
        if torch.is_tensor(t_enter):
            te = t_enter.to(device=dev, dtype=torch.int32)
        else:
            te = torch.tensor(int(t_enter), dtype=torch.int32, device=dev)
        if torch.is_tensor(t_exit):
            tx = t_exit.to(device=dev, dtype=torch.int32)
        else:
            tx = torch.tensor(int(t_exit), dtype=torch.int32, device=dev)
        armed = z_old.abs() > 1
        pos_thr = torch.where(z_old < 0, tx, te)
        neg_thr = torch.where(z_old > 0, tx, te)
        one = torch.ones_like(pos_thr)
        pos_thr = torch.where(armed, one, pos_thr)
        neg_thr = torch.where(armed, one, neg_thr)
        pos = new_votes >= pos_thr
        neg = new_votes <= -neg_thr
        nonarmed = ~armed
        z_inc = (z_old + pos.to(torch.int16) - neg.to(torch.int16)).clamp(-1, 1)
        z_new = torch.where(nonarmed, z_inc, z_old)
        exit_pos = nonarmed & (z_old == -1) & pos
        exit_neg = nonarmed & (z_old == 1) & neg
        z_new = torch.where(exit_pos, torch.full_like(z_new, 2), z_new)
        z_new = torch.where(exit_neg, torch.full_like(z_new, -2), z_new)
        arm_pos = z_old == 2
        arm_neg = z_old == -2
        commit_pos = arm_pos & pos
        commit_neg = arm_neg & neg
        disarm = (arm_pos & neg) | (arm_neg & pos)
        z_new = torch.where(commit_pos, torch.ones_like(z_new), z_new)
        z_new = torch.where(commit_neg, -torch.ones_like(z_new), z_new)
        z_new = torch.where(disarm, torch.zeros_like(z_new), z_new)
        reset = (nonarmed & (pos | neg)) | commit_pos | commit_neg
        v_out = torch.where(reset, torch.zeros_like(new_votes), new_votes)
        w_old = torch.where(z_old.abs() > 1, torch.zeros_like(z_old), z_old)
        w_new = torch.where(z_new.abs() > 1, torch.zeros_like(z_new), z_new)
        return (
            z_new,
            v_out,
            w_new != w_old,
            commit_pos | commit_neg,
            disarm,
        )

    @staticmethod
    def _flip_conditions(
        new_votes: torch.Tensor,
        z_old: torch.Tensor,
        t_enter,
        t_exit,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Flip masks for scalar or per-column thresholds (broadcastable).

        K=1 splits the threshold by transition type: 0 -> +/-1 uses ``enter``
        and +/-1 -> 0 uses ``exit``.  With both scales 1.0 (or equal scalar
        thresholds) this reduces to the legacy single symmetric threshold.
        """
        if not torch.is_tensor(t_enter):
            t_enter = torch.tensor(int(t_enter), dtype=torch.int32, device=z_old.device)
        if not torch.is_tensor(t_exit):
            t_exit = torch.tensor(int(t_exit), dtype=torch.int32, device=z_old.device)
        pos_thr = torch.where(z_old < 0, t_exit, t_enter)
        neg_thr = torch.where(z_old > 0, t_exit, t_enter)
        return new_votes >= pos_thr, new_votes <= -neg_thr

    def _apply_update(self, grad_w: torch.Tensor, lr: float) -> None:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = norm_quant_int8(x, use_triton=self.use_triton)
        return _PTPTLinearFn.apply(x_q, self)

    # --------------------------------------------------------------- metadata
    def persistent_state_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.state_dict().values())


class PTPTTopKLinear(_PTPTBase):
    """PTPT-TopK: int8 top-k sign-vote counters, thresholds T=(4,8,16)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_planes: int = 3,
        top_k_frac: float = 0.25,
        use_triton: bool = True,
        update_in_backward: bool = True,
        n_bisect: int = 12,
        use_col_scale: bool = False,
        calr: bool = False,
        calr_gate: float = 0.0,
        fs_rank: int = 0,
        movable_only: bool = False,
        thresh_enter_scale: float = 1.0,
        thresh_exit_scale: float = 1.0,
        curv_thresh: bool = False,
        curv_alpha: float = 0.5,
        urgency: bool = False,
        urgency_eta: float = 0.5,
        pzdr: bool = False,
        ortho_steps: int = 0,
        ortho_blend: float = 1.0,
        ortho_eff_rank_thresh: float = 0.0,
        ortho_pre_vcol: bool = False,
        ortho_gate_every: int = 1,
    ):
        super().__init__(
            in_features,
            out_features,
            num_planes=num_planes,
            top_k_frac=top_k_frac,
            use_triton=use_triton,
            update_in_backward=update_in_backward,
            n_bisect=n_bisect,
            use_col_scale=use_col_scale,
            calr=calr,
            calr_gate=calr_gate,
            fs_rank=fs_rank,
            movable_only=movable_only,
            thresh_enter_scale=thresh_enter_scale,
            thresh_exit_scale=thresh_exit_scale,
            curv_thresh=curv_thresh,
            curv_alpha=curv_alpha,
            urgency=urgency,
            urgency_eta=urgency_eta,
            pzdr=pzdr,
            ortho_steps=ortho_steps,
            ortho_blend=ortho_blend,
            ortho_eff_rank_thresh=ortho_eff_rank_thresh,
            ortho_pre_vcol=ortho_pre_vcol,
            ortho_gate_every=ortho_gate_every,
        )
        self.register_buffer("votes", torch.zeros(out_features, in_features, dtype=torch.int8))

    def _reset_votes(self) -> None:
        self.votes.zero_()

    def _calr_votes(self) -> torch.Tensor:
        return self.votes

    def _thresholds(self) -> tuple[int, int]:
        if self.active_planes == 3:
            return 4, 13
        if self.active_planes == 2:
            return 8, 4
        if self.k1_threshold is None:
            return 16, 1
        return max(1, int(round(self.k1_threshold))), 1

    @torch.no_grad()
    def _apply_update_fs(self, grad_w: torch.Tensor, lr: float) -> None:
        """Factorized-scale direct ternary update (PTPT-FS).

        Effective weight is W = gamma_r * c_j * z * s, with s = exp(UV^T).
        The ternary code z still receives the master-free vote update; the
        small side factors U,V receive the exact analytic gradient of the
        effective linear layer, which AdamW applies after the backward pass.
        """
        g_eff = grad_w.to(torch.float32).contiguous()
        s = self._fs_scale()
        c_old = (
            self.col_scale.to(torch.float32).unsqueeze(0)
            if self.use_col_scale
            else torch.ones((1, self.in_features), dtype=torch.float32, device=g_eff.device)
        )
        old_gamma = self.gamma.to(torch.float32).clone()
        z_old = self.z_int.to(torch.float32)
        # At K=1 with CALR, scale gradients use q instead of the bare trit z.
        scale_unit_old = self._calr_unit_weight() if self._calr_active() else z_old

        # Gradient wrt gamma: sum_j g_eff * c * q * s.  The helper multiplies
        # by _unit_weight(include_calr=True), which is q when CALR is active.
        g_for_gamma = (g_eff * c_old * s).contiguous()
        self._update_gamma_torch(g_for_gamma, lr)

        # Exact gradient wrt z: g_eff * gamma * c * s.
        g_z = (g_eff * old_gamma * c_old * s).contiguous()
        if self.track_sensitivity:
            self._update_sensitivity(g_z)

        k = max(1, int(self.in_features * self.top_k_frac))
        thresh, max_z = self._thresholds()
        t_enter, t_exit = self._vote_thresholds(thresh, 127)
        inv_c = self._update_v_col(g_z)
        z_old = self.z_int.to(torch.int16)
        scores = self._selection_scores(g_z, inv_c, thresh)
        if self.movable_only:
            movable = self._movable_mask(g_z, z_old, max_z)
            scores = torch.where(
                movable, scores, torch.full_like(scores, -1.0)
            )
        idx = self._topk_indices(scores, k)
        vote_dir = torch.zeros_like(self.votes)
        gathered = g_z.gather(1, idx)
        if self.movable_only:
            gathered = torch.where(
                movable.gather(1, idx), gathered, torch.zeros_like(gathered)
            )
        vote_dir.scatter_(1, idx, (-gathered.sign()).to(torch.int8))
        new_votes = (self.votes.to(torch.int16) + vote_dir.to(torch.int16)).clamp(-127, 127)
        pos_flip, neg_flip = self._flip_conditions(new_votes, z_old, t_enter, t_exit)
        flipped = pos_flip | neg_flip
        z_new = (
            z_old + pos_flip.to(torch.int16) - neg_flip.to(torch.int16)
        ).clamp(-max_z, max_z)
        new_votes[flipped] = 0
        self._record_flips_torch((z_new != z_old).sum())

        # Analytic gradients for the low-rank scale factors, using pre-update
        # q (or z when CALR is inactive) / gamma / s: dL/da_ij = g_z * unit.
        dL_da = g_z * scale_unit_old
        du = dL_da @ self.fs_v.float()
        dv = dL_da.t() @ self.fs_u.float()
        for param, g in ((self.fs_u, du), (self.fs_v, dv)):
            gg = g.to(param.dtype)
            if param.grad is None:
                param.grad = gg.clone()
            else:
                param.grad.add_(gg)

        # Column-scale update (same normalized rule as the non-FS layers),
        # using the pre-update gamma/z/s snapshot.
        if self.use_col_scale:
            grad_c = (g_eff * old_gamma * scale_unit_old * s).sum(dim=0)
            c_rms = grad_c.abs().mean().clamp(min=1e-8)
            step = (grad_c / c_rms).clamp(-3.0, 3.0)
            new_c = (
                self.col_scale.to(torch.float32) * (1.0 - float(lr) * 0.5 * step)
            ).clamp(0.25, 4.0)
            norm = new_c.square().mean().sqrt().clamp(min=1e-8)
            self.col_scale.copy_((new_c / norm).to(self.col_scale.dtype))
            self.gamma.mul_(norm.to(self.gamma.dtype))

        self.z_int.copy_(z_new.to(torch.int8))
        self.votes.copy_(new_votes.to(torch.int8))

    def _apply_update(self, grad_w: torch.Tensor, lr: float) -> None:
        grad_w = grad_w.to(torch.float32).contiguous()
        if self.fs_rank > 0:
            self._apply_update_fs(grad_w, lr)
            return
        if self.track_sensitivity:
            self._update_sensitivity(grad_w)
        k = max(1, int(self.in_features * self.top_k_frac))
        thresh, max_z = self._thresholds()
        snapshot = self._snapshot_for_col_scale()
        raw_grad = grad_w
        if snapshot is not None:
            # Gradient with respect to the effective weight gamma*c*w_unit.
            grad_w = (grad_w * self.col_scale.to(torch.float32).unsqueeze(0)).contiguous()

        # PTPT-Ortho: keep exact first-order gradients for continuous gamma /
        # col_scale updates (and v_col when ortho_pre_vcol=True), and
        # orthogonalize only the transient vote matrix.
        use_pre_vcol = bool(self.ortho_steps > 0 and self.ortho_pre_vcol)
        inv_c_raw: torch.Tensor | None = None
        if use_pre_vcol:
            inv_c_raw = self._update_v_col(grad_w)
            g_in = (grad_w * inv_c_raw.unsqueeze(0)).contiguous()
        else:
            g_in = grad_w

        if self.ortho_steps > 0:
            recompute_gate = (
                self.ortho_eff_rank_thresh > 0.0
                and (
                    self._ortho_cached_alpha is None
                    or (self._ortho_step_idx % self.ortho_gate_every) == 0
                )
            )
            cached_a = None if recompute_gate else self._ortho_cached_alpha
            g_vote, alpha_used, r_norm = newton_schulz_ortho(
                g_in,
                steps=self.ortho_steps,
                blend=self.ortho_blend,
                eff_rank_thresh=self.ortho_eff_rank_thresh,
                cached_alpha=cached_a,
            )
            self._ortho_step_idx += 1
            if recompute_gate:
                self._ortho_cached_alpha = alpha_used
                self._ortho_last_r_norm = r_norm
            self._update_gamma_torch(grad_w, lr)
            triton_lr = 0.0
        else:
            g_vote = grad_w
            triton_lr = lr

        if self._triton_ok():
            t_enter, t_exit = self._scaled_vote_thresholds(thresh, 127)
            s_vec = self._curv_scale_vec()
            if s_vec is not None:
                self._thr_scale_buf.copy_(s_vec)
            if use_pre_vcol:
                # g_vote is already column-preconditioned; avoid double-scaling.
                if not hasattr(self, "_ones_invc_buf"):
                    self.register_buffer(
                        "_ones_invc_buf",
                        torch.ones(
                            self.in_features,
                            dtype=torch.float32,
                            device=grad_w.device,
                        ),
                        persistent=False,
                    )
                inv_c = self._ones_invc_buf
            else:
                inv_c = self._update_v_col(g_vote)
            triton_topk_gamma_vote_step(
                g_vote,
                self.votes,
                self.z_int,
                self._lut_3,
                self.gamma,
                inv_c,
                self._grad_gamma_buf,
                triton_lr,
                k,
                t_enter,
                max_z,
                self.active_planes,
                self.beta1,
                flip_count_buf=self._flip_tmp,
                thresh_exit=t_exit,
                movable_only=self.movable_only,
                n_bisect=self.n_bisect,
                calr=self._calr_active(),
                calr_gate=self.calr_gate,
                thr_scale=self._thr_scale_buf,
                urgency=self.urgency,
                urgency_eta=self.urgency_eta,
                pzdr=self.pzdr,
                rev_count_buf=self._pzdr_rev_tmp,
                disarm_count_buf=self._pzdr_disarm_tmp,
            )
            self._record_flips_triton()
            self._update_col_scale(raw_grad, lr, snapshot)
            return

        t_enter, t_exit = self._vote_thresholds(thresh, 127)
        if self.ortho_steps == 0:
            self._update_gamma_torch(grad_w, lr)
        if use_pre_vcol:
            inv_c = torch.ones(
                self.in_features, dtype=torch.float32, device=grad_w.device
            )
        else:
            inv_c = self._update_v_col(g_vote)
        z_old = self.z_int.to(torch.int16)
        scores = self._selection_scores(g_vote, inv_c, thresh)
        if self.movable_only:
            movable = self._movable_mask(g_vote, z_old, max_z)
            scores = torch.where(movable, scores, torch.full_like(scores, -1.0))
        idx = self._topk_indices(scores, k)

        vote_dir = torch.zeros_like(self.votes)
        gathered = g_vote.gather(1, idx)
        if self.movable_only:
            gathered = torch.where(
                movable.gather(1, idx), gathered, torch.zeros_like(gathered)
            )
        vote_dir.scatter_(1, idx, (-gathered.sign()).to(torch.int8))

        new_votes = (self.votes.to(torch.int16) + vote_dir.to(torch.int16)).clamp(-127, 127)
        if self.pzdr and self.active_planes == 1:
            z_new, new_votes, flip_mask, rev_mask, disarm_mask = self._pzdr_transition(
                new_votes, z_old, t_enter, t_exit
            )
            self._record_flips_torch(flip_mask.sum())
            self._pzdr_rev_total += int(rev_mask.sum().item())
            self._pzdr_disarm_total += int(disarm_mask.sum().item())
        else:
            pos_flip, neg_flip = self._flip_conditions(new_votes, z_old, t_enter, t_exit)
            flipped = pos_flip | neg_flip
            z_new = (
                z_old + pos_flip.to(torch.int16) - neg_flip.to(torch.int16)
            ).clamp(-max_z, max_z)
            new_votes[flipped] = 0
            self._record_flips_torch((z_new != z_old).sum())
        self.z_int.copy_(z_new.to(torch.int8))
        self.votes.copy_(new_votes.to(torch.int8))
        self._update_col_scale(raw_grad, lr, snapshot)


class PTPT4BitLinear(_PTPTBase):
    """PTPT-4Bit: nibble-packed 4-bit counters, thresholds T=(4,6,7).

    At K=1 the top-k fraction is halved (0.25 -> 0.125) to rate-match the lower
    threshold T=7 to an effective int8 threshold of 14.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_planes: int = 3,
        top_k_frac: float = 0.25,
        use_triton: bool = True,
        update_in_backward: bool = True,
        n_bisect: int = 12,
        use_col_scale: bool = False,
        calr: bool = False,
        calr_gate: float = 0.0,
        fs_rank: int = 0,
        movable_only: bool = False,
        thresh_enter_scale: float = 1.0,
        thresh_exit_scale: float = 1.0,
        curv_thresh: bool = False,
        curv_alpha: float = 0.5,
        urgency: bool = False,
        urgency_eta: float = 0.5,
    ):
        if fs_rank:
            raise ValueError("PTPT-FS is currently implemented for PTPTTopKLinear only")
        if curv_thresh:
            raise ValueError("curv_thresh is implemented for PTPTTopKLinear only")
        if urgency:
            raise ValueError("urgency is implemented for PTPTTopKLinear only")
        if in_features % 2 != 0:
            raise ValueError("in_features must be even for 4-bit nibble packing")
        super().__init__(
            in_features,
            out_features,
            num_planes=num_planes,
            top_k_frac=top_k_frac,
            use_triton=use_triton,
            update_in_backward=update_in_backward,
            n_bisect=n_bisect,
            use_col_scale=use_col_scale,
            calr=calr,
            calr_gate=calr_gate,
            movable_only=movable_only,
            thresh_enter_scale=thresh_enter_scale,
            thresh_exit_scale=thresh_exit_scale,
        )
        self.register_buffer(
            "votes_4bit", torch.full((out_features, in_features // 2), 0x88, dtype=torch.uint8)
        )

    def _reset_votes(self) -> None:
        self.votes_4bit.fill_(0x88)

    def _calr_votes(self) -> torch.Tensor:
        return self._unpack_votes()

    def _thresholds(self) -> tuple[int, int]:
        if self.active_planes == 3:
            return 4, 13
        if self.active_planes == 2:
            return 6, 4
        if self.k1_threshold is None:
            return 7, 1
        return max(1, min(7, int(round(self.k1_threshold)))), 1

    def _unpack_votes(self) -> torch.Tensor:
        lo = (self.votes_4bit & 0x0F).to(torch.int16) - 8
        hi = ((self.votes_4bit >> 4) & 0x0F).to(torch.int16) - 8
        return torch.stack((lo, hi), dim=-1).reshape(self.out_features, self.in_features)

    def _pack_votes(self, votes: torch.Tensor) -> None:
        padded = F.pad(votes, (0, self.in_features % 2), value=0)
        biased = (padded + 8).to(torch.uint8).view(self.out_features, -1, 2)
        self.votes_4bit.copy_(biased[:, :, 0] | (biased[:, :, 1] << 4))

    def _apply_update(self, grad_w: torch.Tensor, lr: float) -> None:
        grad_w = grad_w.to(torch.float32).contiguous()
        if self.track_sensitivity:
            self._update_sensitivity(grad_w)
        # Rate-match the 4-bit counter threshold at K=1: half the vote
        # fraction relative to the configured top_k_frac (0.25 -> 0.125).
        frac = (
            0.5 * self.top_k_frac
            if self.active_planes == 1
            else self.top_k_frac
        )
        k = max(1, int(self.in_features * frac))
        thresh, max_z = self._thresholds()
        t_enter, t_exit = self._scaled_vote_thresholds(thresh, 7)
        snapshot = self._snapshot_for_col_scale()
        raw_grad = grad_w
        if snapshot is not None:
            grad_w = (grad_w * self.col_scale.to(torch.float32).unsqueeze(0)).contiguous()

        if self._triton_ok() and not self._calr_active():
            triton_4bit_gamma_vote_step(
                grad_w,
                self.votes_4bit,
                self.z_int,
                self._lut_3,
                self.gamma,
                self._grad_gamma_buf,
                lr,
                k,
                t_enter,
                max_z,
                self.active_planes,
                self.beta1,
                flip_count_buf=self._flip_tmp,
                thresh_exit=t_exit,
                movable_only=self.movable_only,
                n_bisect=self.n_bisect,
            )
            self._record_flips_triton()
            self._update_col_scale(raw_grad, lr, snapshot)
            return

        self._update_gamma_torch(grad_w, lr)
        z_old = self.z_int.to(torch.int16)
        scores = grad_w.abs()
        if self.movable_only:
            movable = self._movable_mask(grad_w, z_old, max_z)
            scores = torch.where(movable, scores, torch.full_like(scores, -1.0))
        idx = self._topk_indices(scores, k)
        vote_dir = torch.zeros(
            (self.out_features, self.in_features), dtype=torch.int16, device=grad_w.device
        )
        gathered = grad_w.gather(1, idx)
        if self.movable_only:
            gathered = torch.where(
                movable.gather(1, idx), gathered, torch.zeros_like(gathered)
            )
        vote_dir.scatter_(1, idx, (-gathered.sign()).to(torch.int16))

        new_votes = (self._unpack_votes() + vote_dir).clamp(-7, 7)
        pos_flip, neg_flip = self._flip_conditions(new_votes, z_old, t_enter, t_exit)
        flipped = pos_flip | neg_flip
        z_new = (
            z_old + pos_flip.to(torch.int16) - neg_flip.to(torch.int16)
        ).clamp(-max_z, max_z)
        self._record_flips_torch((z_new != z_old).sum())
        self.z_int.copy_(z_new.to(torch.int8))
        new_votes[flipped] = 0
        self._pack_votes(new_votes)
        self._update_col_scale(raw_grad, lr, snapshot)
