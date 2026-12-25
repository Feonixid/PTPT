"""Faithful Ternary Backpropagation (TBP) layer.

Implements Algorithm 1 of

    A. E. N. de Sousa, "Ternary Backpropagation: Training and Fine-Tuning
    Ternary Networks Without Master Weights" (2026).

Per ternary weight the persistent state is only
  * a 2-bit value W in {-1, 0, +1}, and
  * a signed 4-, 5-, or 6-bit counter C with threshold T <= 2**(bits-1).

There are no full-precision master weights, no optimizer state, and no learning
rate for W.  The update is applied inside this layer's backward pass, using the
pre-update ternary weight for the input gradient and the transient vote matrix
G = g_output^T X_hat for the per-row selection.

For each output row independently:
  1. k_r = floor(k * n_in) + Bernoulli(frac(k * n_in)) movable weights are
     selected by largest |G| (ties broken by ascending column index).
  2. A weight is movable only if its vote direction d = -sign(G) can change W
     by one within {-1, 0, +1}: d=+1 needs W <= 0, d=-1 needs W >= 0.
  3. C <- C + d if sign(C) == d, else C <- d.
  4. If |C| >= T: W <- W + sign(C), C <- 0.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .activations import norm_quant_int8
from .packing import (
    pack_counters,
    pack_ternary,
    packed_words,
    unpack_counters,
    unpack_ternary,
)


class _TBPLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_q: torch.Tensor, layer: "TBPLinear", bias):
        ctx.save_for_backward(x_q)
        ctx.layer = layer
        w_eff = layer._effective_weight(out_dtype=x_q.dtype)
        return F.linear(x_q, w_eff, bias)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x_q,) = ctx.saved_tensors
        layer: TBPLinear = ctx.layer

        # Error to the layer below uses pre-update weights.  The update happens
        # only after this product, so layer-by-layer backward applies TBP in
        # the order of Algorithm 1.
        w_pre = layer._effective_weight(out_dtype=grad_output.dtype)
        grad_x = grad_output @ w_pre

        go2 = grad_output.reshape(-1, grad_output.shape[-1]).to(torch.float32)
        x2 = x_q.reshape(-1, x_q.shape[-1]).to(torch.float32)
        grad_w = go2.t() @ x2  # transient votes G; TF32/fp32 matmul

        grad_bias = None
        if layer.bias is not None:
            grad_bias = go2.sum(dim=0).to(layer.bias.dtype)

        layer._record_grad(grad_w)
        return grad_x, None, grad_bias


class TBPLinear(nn.Module):
    """Ternary linear layer trained by exact TBP vote counters."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        *,
        counter_bits: int = 4,
        threshold: int | None = None,
        k_frac: float = 0.005,
        init: str = "sign",
        init_scale: float | None = None,
        use_triton: bool = True,
        update_in_backward: bool = True,
    ):
        super().__init__()
        if counter_bits not in (4, 5, 6):
            raise ValueError("counter_bits must be 4, 5, or 6")
        max_threshold = 1 << (counter_bits - 1)
        if threshold is None:
            threshold = max_threshold
        if not (1 <= int(threshold) <= max_threshold):
            raise ValueError(
                f"threshold must be in [1, {max_threshold}] for {counter_bits}-bit counters"
            )
        if not (0.0 <= float(k_frac) <= 1.0):
            raise ValueError("k_frac must be in [0, 1]")
        if init not in ("sign", "absmean"):
            raise ValueError("init must be 'sign' or 'absmean'")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.counter_bits = int(counter_bits)
        self.threshold = int(threshold)
        self.k_frac = float(k_frac)
        self.use_triton = bool(use_triton)
        self.update_in_backward = bool(update_in_backward)
        self._update_count = 0
        self._pending_grad_w: torch.Tensor | None = None

        with torch.no_grad():
            raw = torch.randn(self.out_features, self.in_features)
            if init == "sign":
                w_init = raw.sign().to(torch.int8)
            else:
                scale_q = raw.abs().mean().clamp(min=1e-5)
                w_init = (raw / scale_q).round().clamp(-1, 1).to(torch.int8)
            if init_scale is None:
                init_scale = 1.0 / math.sqrt(self.in_features)

            self.register_buffer("w_packed", pack_ternary(w_init))
            # Initialise every counter field explicitly to signed zero (encoded
            # with bias 2**(bits-1)); all-zero words are *not* zero counters.
            zeros_c = torch.zeros(
                (self.out_features, self.in_features), dtype=torch.int16
            )
            self.register_buffer(
                "counters", pack_counters(zeros_c, self.counter_bits)
            )
            self.register_buffer(
                "scale", torch.tensor(float(init_scale), dtype=torch.float32)
            )

        self.bias = nn.Parameter(torch.zeros(self.out_features)) if bias else None

    # ------------------------------------------------------------- accessors
    @torch.no_grad()
    def ternary_weight(self) -> torch.Tensor:
        """Return the unpacked int8 ternary weight (transient, not state)."""
        return unpack_ternary(self.w_packed, self.in_features)

    @torch.no_grad()
    def counters_int(self) -> torch.Tensor:
        """Return unpacked int16 counters (transient, not state)."""
        return unpack_counters(self.counters, self.in_features, self.counter_bits)

    @torch.no_grad()
    def set_weights(self, w: torch.Tensor) -> None:
        if w.shape != (self.out_features, self.in_features):
            raise ValueError("weight shape mismatch")
        self.w_packed.copy_(pack_ternary(w.to(device=self.w_packed.device)))

    @torch.no_grad()
    def set_counters(self, c: torch.Tensor) -> None:
        if c.shape != (self.out_features, self.in_features):
            raise ValueError("counter shape mismatch")
        self.counters.copy_(
            pack_counters(c.to(device=self.counters.device), self.counter_bits)
        )

    def _effective_weight(self, out_dtype: torch.dtype) -> torch.Tensor:
        w = self.ternary_weight().to(out_dtype)
        return w * self.scale.to(device=w.device, dtype=out_dtype)

    def persistent_state_bytes(self) -> int:
        """Bytes of persistent TBP state (weights + counters + scale)."""
        return sum(t.numel() * t.element_size() for t in self.state_dict().values())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = norm_quant_int8(x, use_triton=self.use_triton)
        return _TBPLinearFn.apply(x_q, self, self.bias)

    # ---------------------------------------------------------------- update
    @torch.no_grad()
    def _record_grad(self, grad_w: torch.Tensor) -> None:
        """Apply TBP immediately, or accumulate for one summed-microbatch step.

        Byte-for-byte Algorithm 1 applies the update in backward.  With
        gradient accumulation the trainer temporarily sets
        ``update_in_backward=False`` so all microbatches contribute to one
        summed G before a single vote step (``finish_step``).
        """
        if self.update_in_backward:
            self._tbp_update(grad_w)
        elif self._pending_grad_w is None:
            self._pending_grad_w = grad_w.to(torch.float32)
        else:
            self._pending_grad_w.add_(grad_w)

    @torch.no_grad()
    def finish_step(self) -> bool:
        if self.update_in_backward or self._pending_grad_w is None:
            return False
        grad_w = self._pending_grad_w
        self._pending_grad_w = None
        self._tbp_update(grad_w)
        return True

    @torch.no_grad()
    def _tbp_update(self, grad_w: torch.Tensor) -> None:
        """One exact TBP step from transient fp32 votes ``grad_w``."""
        grad_w = grad_w.to(torch.float32)
        rows, cols = grad_w.shape
        if (rows, cols) != (self.out_features, self.in_features):
            raise RuntimeError("gradient shape mismatch in TBPLinear")

        w = unpack_ternary(self.w_packed, cols)  # int8
        c_old = unpack_counters(self.counters, cols, self.counter_bits)  # int16

        # Movable positions depend on both the current ternary state and vote
        # direction d = -sign(G).
        pos_g = grad_w > 0.0  # d = -1, allowed iff W >= 0
        neg_g = grad_w < 0.0  # d = +1, allowed iff W <= 0
        movable = (pos_g & (w >= 0)) | (neg_g & (w <= 0))

        # Stochastic per-row cardinality k_r = floor(k*n) + Bernoulli(frac).
        k_float = float(self.k_frac) * cols
        k_base = int(math.floor(k_float))
        frac = k_float - k_base
        if k_base >= cols:
            k_rows = torch.full((rows,), cols, dtype=torch.int32, device=grad_w.device)
        else:
            k_rows = torch.full((rows,), k_base, dtype=torch.int32, device=grad_w.device)
            if frac > 0.0:
                draws = torch.rand(rows, device=grad_w.device) < frac
                k_rows = k_rows + draws.to(torch.int32)
        k_max = int(min(cols, k_base + (1 if frac > 0.0 else 0)))
        if k_max <= 0:
            return

        # Select exact per-row top-k among movable positions, ties by column.
        masked = torch.where(
            movable, grad_w.abs(), torch.full_like(grad_w, float("-inf"))
        )
        top_vals = torch.topk(masked, k_max, dim=1, largest=True, sorted=True).values
        valid_k = k_rows > 0
        kth_val = torch.full(
            (rows,), float("-inf"), dtype=torch.float32, device=grad_w.device
        )
        if valid_k.any():
            gather_idx = (k_rows[valid_k] - 1).to(torch.long)
            kth_val[valid_k] = top_vals[valid_k, gather_idx]
        threshold = torch.where(valid_k, kth_val, torch.full_like(kth_val, float("inf")))
        scores = grad_w.abs()
        greater = movable & (scores > threshold[:, None])
        equal = movable & (scores == threshold[:, None])
        remaining = (k_rows - greater.sum(dim=1)).clamp(min=0)
        tie_rank = torch.cumsum(equal.to(torch.int32), dim=1)
        selected = greater | (equal & (tie_rank <= remaining[:, None]))

        # Direction d = -sign(G) for selected positions.
        d = torch.where(
            selected,
            torch.where(grad_w > 0.0, -1, torch.where(grad_w < 0.0, 1, 0)),
            0,
        ).to(torch.int32)
        c32 = c_old.to(torch.int32)
        sel_i = selected.to(torch.int32)
        # Same-direction vote continues; an opposite vote restarts at d.
        same_dir = (c32 * d) > 0
        c_step = torch.where(
            sel_i != 0,
            torch.where(same_dir, c32 + d, d),
            c32,
        )
        flipped = (sel_i != 0) & (c_step.abs() >= self.threshold)

        w_new = torch.where(flipped, w.to(torch.int32) + c_step.sign(), w.to(torch.int32))
        w_new = w_new.clamp(-1, 1).to(torch.int8)
        c_new = torch.where(flipped, torch.zeros_like(c_step), c_step)

        self.w_packed.copy_(pack_ternary(w_new))
        self.counters.copy_(pack_counters(c_new.to(torch.int16), self.counter_bits))
        self._update_count += 1
