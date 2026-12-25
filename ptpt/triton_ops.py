"""Optional Triton kernels for PTPT v2.

All ops have exact PyTorch reference implementations in the layer modules.  The
Triton paths are used only when ``HAS_TRITON`` is true, the tensor is on CUDA,
and the owning layer has ``use_triton=True``.

Kernels:
  * ``triton_lut_decode``              - int8 z -> bf16/fp16/fp32 effective weight
  * ``triton_topk_gamma_vote_step``    - one fused PTPT-TopK update (int8 votes)
  * ``triton_4bit_gamma_vote_step``    - one fused PTPT-4Bit update (nibble votes)
  * ``triton_norm_quant_forward``      - fused RMSNorm + per-token INT8 absmax quant
  * ``triton_norm_quant_backward``     - fused STE backward for the above
"""

import os

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice as _libdevice

    HAS_TRITON = True
except Exception:  # pragma: no cover - depends on optional Triton install
    HAS_TRITON = False
    triton = None
    tl = None
    _libdevice = None

if os.environ.get("PTPT_DISABLE_TRITON", "0") == "1":  # allow forcing reference paths
    HAS_TRITON = False


def _next_power_of_2(n: int) -> int:
    return 1 << (max(1, int(n)) - 1).bit_length()


if HAS_TRITON:

    # ------------------------------------------------------------------ decode
    @triton.jit
    def _lut_decode_kernel(
        z_ptr,
        lut_ptr,
        gamma_ptr,
        out_ptr,
        n_elements,
        n_cols,
        active_planes: tl.constexpr,
        beta1,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        rows = offs // n_cols
        z = tl.load(z_ptr + offs, mask=mask, other=0).to(tl.int32)

        if active_planes == 3:
            w_unit = tl.load(lut_ptr + (z + 13), mask=mask, other=0.0).to(tl.float32)
        elif active_planes == 2:
            u = z + 4
            t1 = (u % 3) - 1
            t0 = (u // 3) - 1
            w_unit = t0.to(tl.float32) + (beta1 / 3.0) * t1.to(tl.float32)
        else:
            # PZDR armed zeros use codes +/-2 and decode to 0 (no-op otherwise).
            w_unit = tl.where(tl.abs(z) > 1, 0, z).to(tl.float32)

        g = tl.load(gamma_ptr + rows, mask=mask, other=1.0).to(tl.float32)
        out = (w_unit * g).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offs, out, mask=mask)

    # -------------------------------------------------------------- PTPT-TopK
    @triton.jit
    def _topk_update_kernel(
        grad_ptr,
        votes_ptr,
        z_ptr,
        lut_ptr,
        inv_c_ptr,
        thr_scale_ptr,
        grad_gamma_ptr,
        flip_count_ptr,
        n_cols,
        k_target,
        thresh,
        thresh_exit,
        max_z,
        active_planes: tl.constexpr,
        beta1,
        movable_only: tl.constexpr,
        calr: tl.constexpr,
        calr_gate,
        urgency: tl.constexpr,
        urgency_eta,
        pzdr: tl.constexpr,
        rev_count_ptr,
        disarm_count_ptr,
        stride_g,
        stride_v,
        stride_z,
        BLOCK_N: tl.constexpr,
        N_BISECT: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < n_cols

        g = tl.load(grad_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
        z = tl.load(z_ptr + row * stride_z + cols, mask=mask, other=0).to(tl.int32)
        # Optional per-column threshold multiplier (curvature-aware vote rule).
        # All ones (or absent) reproduces the scalar threshold rule exactly.
        thr_scale = tl.load(thr_scale_ptr + cols, mask=mask, other=1.0).to(tl.float32)

        if active_planes == 1 and calr:
            # Bounded counter-as-latent-residual code q in [-1, 1].  The vote
            # counter is the existing discrete buffer; no extra state exists.
            # gate=0 gives q=clip(z+votes/T).  gate>0 suppresses residuals
            # until |votes|/T exceeds gate, then ramps linearly to the flip
            # boundary (continuous at |votes|=T).
            v_calr = tl.load(votes_ptr + row * stride_v + cols, mask=mask, other=0).to(
                tl.float32
            )
            t_calr = thresh.to(tl.float32)
            abs_v = tl.abs(v_calr) / t_calr
            ramp = tl.maximum(0.0, abs_v - calr_gate) / (1.0 - calr_gate)
            v_sign = tl.where(
                v_calr > 0.0, 1.0, tl.where(v_calr < 0.0, -1.0, 0.0)
            )
            residual = tl.where(
                calr_gate > 0.0, v_sign * ramp, v_calr / t_calr
            )
            q = z.to(tl.float32) + residual
            w_unit = tl.maximum(-1.0, tl.minimum(1.0, q))
        elif active_planes == 3:
            w_unit = tl.load(lut_ptr + (z + 13), mask=mask, other=0.0).to(tl.float32)
        elif active_planes == 2:
            u = z + 4
            t1 = (u % 3) - 1
            t0 = (u // 3) - 1
            w_unit = t0.to(tl.float32) + (beta1 / 3.0) * t1.to(tl.float32)
        else:
            # PZDR armed zeros (codes +/-2) decode as weight 0.
            w_unit = tl.where(tl.abs(z) > 1, 0, z).to(tl.float32)

        grad_gamma = tl.sum(tl.where(mask, g * w_unit, 0.0), axis=0)
        tl.store(grad_gamma_ptr + row, grad_gamma)

        inv_c = tl.load(inv_c_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        v = tl.load(votes_ptr + row * stride_v + cols, mask=mask, other=0).to(tl.int32)
        urgency_factor = tl.full((BLOCK_N,), 1.0, dtype=tl.float32)
        if urgency:
            # Counter-alignment weighting: votes already pointing in the
            # current vote direction (-sign g) bring a weight closer to a flip,
            # so they get a selection bonus; opposed votes get a penalty.
            t_ref = tl.maximum(thresh.to(tl.float32), 1.0)
            dir_f = tl.where(g > 0.0, -1.0, tl.where(g < 0.0, 1.0, 0.0))
            u = tl.maximum(-1.0, tl.minimum(1.0, v.to(tl.float32) / t_ref))
            urgency_factor = tl.maximum(
                0.0, tl.minimum(2.0, 1.0 + urgency_eta * u * dir_f)
            )
        if movable_only:
            z_mov = tl.where(tl.abs(z) > 1, 0, z) if pzdr else z
            movable = mask & (
                ((g > 0.0) & (z_mov > -max_z)) | ((g < 0.0) & (z_mov < max_z))
            )
            ag = tl.where(movable, tl.abs(g) * inv_c * urgency_factor, -1.0)
        else:
            movable = mask
            ag = tl.where(mask, tl.abs(g) * inv_c * urgency_factor, 0.0)

        # Bisection finds a threshold `hi` with count(ag > hi) <= k.
        lo = tl.zeros((), dtype=tl.float32)
        if movable_only:
            lo = lo - 1.0
        hi = tl.max(ag, axis=0)
        for _ in range(N_BISECT):
            mid = 0.5 * (lo + hi)
            cnt = tl.sum(tl.where(mask & (ag >= mid), 1, 0), axis=0)
            cnt_gt = cnt > k_target
            lo = tl.where(cnt_gt, mid, lo)
            hi = tl.where(cnt_gt, hi, mid)

        # Exact top-k with stable descending tie-break (lower column wins).
        sel = mask & (ag > hi)
        remaining = k_target - tl.sum(sel.to(tl.int32), axis=0)
        while remaining > 0:
            cand = mask & (sel == 0)
            vmax = tl.max(tl.where(cand, ag, -2.0), axis=0)
            eq = cand & (ag == vmax)
            n_eq = tl.sum(eq.to(tl.int32), axis=0)
            if n_eq <= remaining:
                sel = sel | eq
                remaining = remaining - n_eq
            else:
                rank = tl.cumsum(eq.to(tl.int32), axis=0)
                sel = sel | (eq & (rank <= remaining))
                remaining = 0

        vote_dir = tl.where(
            sel & movable,
            tl.where(g > 0.0, -1, tl.where(g < 0.0, 1, 0)),
            0,
        ).to(tl.int32)

        v_new = tl.maximum(-127, tl.minimum(127, v + vote_dir))
        if pzdr:
            # Polarized-zero direct reversal (K=1 only; z codes +/-2 are armed
            # zeros that decode to weight 0).
            armed = tl.abs(z) > 1
            nonarmed = (z >= -1) & (z <= 1)
            need_pos = tl.floor(
                tl.where(z < 0, thresh_exit, thresh).to(tl.float32) * thr_scale + 0.5
            )
            need_neg = tl.floor(
                tl.where(z > 0, thresh_exit, thresh).to(tl.float32) * thr_scale + 0.5
            )
            armed_f = armed.to(tl.float32)
            need_pos = armed_f + (1.0 - armed_f) * need_pos
            need_neg = armed_f + (1.0 - armed_f) * need_neg
            v_new_f = v_new.to(tl.float32)
            pos = v_new_f >= need_pos
            neg = v_new_f <= -need_neg
            z_inc = tl.maximum(
                -1, tl.minimum(1, z + tl.where(pos, 1, 0) - tl.where(neg, 1, 0))
            )
            z_new = tl.where(nonarmed, z_inc, z)
            exit_pos = nonarmed & (z == -1) & pos
            exit_neg = nonarmed & (z == 1) & neg
            z_new = tl.where(exit_pos, 2, z_new)
            z_new = tl.where(exit_neg, -2, z_new)
            arm_pos = z == 2
            arm_neg = z == -2
            commit_pos = arm_pos & pos
            commit_neg = arm_neg & neg
            disarm = (arm_pos & neg) | (arm_neg & pos)
            z_new = tl.where(commit_pos, 1, z_new)
            z_new = tl.where(commit_neg, -1, z_new)
            z_new = tl.where(disarm, 0, z_new)
            reset = (nonarmed & (pos | neg)) | commit_pos | commit_neg
            v_out = tl.where(reset, 0, v_new)
            w_old = tl.where(tl.abs(z) > 1, 0, z)
            w_new = tl.where(tl.abs(z_new) > 1, 0, z_new)
            n_flip = tl.sum(tl.where(mask & (w_new != w_old), 1, 0), axis=0)
            n_rev = tl.sum(
                tl.where(mask & (commit_pos | commit_neg), 1, 0), axis=0
            )
            n_dis = tl.sum(tl.where(mask & disarm, 1, 0), axis=0)
            tl.store(flip_count_ptr + row, n_flip)
            tl.store(rev_count_ptr + row, n_rev)
            tl.store(disarm_count_ptr + row, n_dis)
        else:
            need_pos = tl.floor(
                tl.where(z < 0, thresh_exit, thresh).to(tl.float32) * thr_scale + 0.5
            )
            need_neg = tl.floor(
                tl.where(z > 0, thresh_exit, thresh).to(tl.float32) * thr_scale + 0.5
            )
            v_new_f = v_new.to(tl.float32)
            pos = v_new_f >= need_pos
            neg = v_new_f <= -need_neg
            flipped = pos | neg
            z_new = tl.maximum(
                -max_z, tl.minimum(max_z, z + tl.where(pos, 1, 0) - tl.where(neg, 1, 0))
            )
            v_out = tl.where(flipped, 0, v_new)
            n_flip = tl.sum(tl.where(mask & (z_new != z), 1, 0), axis=0)
            tl.store(flip_count_ptr + row, n_flip)

        tl.store(z_ptr + row * stride_z + cols, z_new.to(tl.int8), mask=mask)
        tl.store(votes_ptr + row * stride_v + cols, v_out.to(tl.int8), mask=mask)

    # --------------------------------------------------------------- PTPT-4Bit
    @triton.jit
    def _4bit_update_kernel(
        grad_ptr,
        votes4_ptr,
        z_ptr,
        lut_ptr,
        grad_gamma_ptr,
        flip_count_ptr,
        n_half,
        k_target,
        thresh,
        thresh_exit,
        max_z,
        active_planes: tl.constexpr,
        beta1,
        movable_only: tl.constexpr,
        stride_g,
        stride_v4,
        stride_z,
        BLOCK_H: tl.constexpr,
        N_BISECT: tl.constexpr,
    ):
        row = tl.program_id(0)
        hcols = tl.arange(0, BLOCK_H)
        mask = hcols < n_half
        c0 = 2 * hcols
        c1 = c0 + 1

        g0 = tl.load(grad_ptr + row * stride_g + c0, mask=mask, other=0.0).to(tl.float32)
        g1 = tl.load(grad_ptr + row * stride_g + c1, mask=mask, other=0.0).to(tl.float32)
        z0 = tl.load(z_ptr + row * stride_z + c0, mask=mask, other=0).to(tl.int32)
        z1 = tl.load(z_ptr + row * stride_z + c1, mask=mask, other=0).to(tl.int32)

        if active_planes == 3:
            w0 = tl.load(lut_ptr + (z0 + 13), mask=mask, other=0.0).to(tl.float32)
            w1 = tl.load(lut_ptr + (z1 + 13), mask=mask, other=0.0).to(tl.float32)
        elif active_planes == 2:
            u0 = z0 + 4
            u1 = z1 + 4
            w0 = ((u0 // 3) - 1).to(tl.float32) + (beta1 / 3.0) * ((u0 % 3) - 1).to(tl.float32)
            w1 = ((u1 // 3) - 1).to(tl.float32) + (beta1 / 3.0) * ((u1 % 3) - 1).to(tl.float32)
        else:
            w0 = z0.to(tl.float32)
            w1 = z1.to(tl.float32)

        grad_gamma = tl.sum(tl.where(mask, g0 * w0 + g1 * w1, 0.0), axis=0)
        tl.store(grad_gamma_ptr + row, grad_gamma)

        if movable_only:
            movable0 = mask & (
                ((g0 > 0.0) & (z0 > -max_z)) | ((g0 < 0.0) & (z0 < max_z))
            )
            movable1 = mask & (
                ((g1 > 0.0) & (z1 > -max_z)) | ((g1 < 0.0) & (z1 < max_z))
            )
            ag0 = tl.where(movable0, tl.abs(g0), -1.0)
            ag1 = tl.where(movable1, tl.abs(g1), -1.0)
        else:
            movable0 = mask
            movable1 = mask
            ag0 = tl.where(mask, tl.abs(g0), 0.0)
            ag1 = tl.where(mask, tl.abs(g1), 0.0)

        lo = tl.zeros((), dtype=tl.float32)
        if movable_only:
            lo = lo - 1.0
        hi = tl.maximum(tl.max(ag0, axis=0), tl.max(ag1, axis=0))
        for _ in range(N_BISECT):
            mid = 0.5 * (lo + hi)
            cnt = tl.sum(
                tl.where(mask & (ag0 >= mid), 1, 0)
                + tl.where(mask & (ag1 >= mid), 1, 0),
                axis=0,
            )
            cnt_gt = cnt > k_target
            lo = tl.where(cnt_gt, mid, lo)
            hi = tl.where(cnt_gt, hi, mid)

        sel0 = mask & (ag0 > hi)
        sel1 = mask & (ag1 > hi)
        remaining = k_target - tl.sum(
            sel0.to(tl.int32) + sel1.to(tl.int32), axis=0
        )
        while remaining > 0:
            cand0 = mask & (sel0 == 0)
            cand1 = mask & (sel1 == 0)
            vmax = tl.maximum(
                tl.max(tl.where(cand0, ag0, -2.0), axis=0),
                tl.max(tl.where(cand1, ag1, -2.0), axis=0),
            )
            eq0 = cand0 & (ag0 == vmax)
            eq1 = cand1 & (ag1 == vmax)
            n_eq = tl.sum(eq0.to(tl.int32) + eq1.to(tl.int32), axis=0)
            if n_eq <= remaining:
                sel0 = sel0 | eq0
                sel1 = sel1 | eq1
                remaining = remaining - n_eq
            else:
                # Column order is c0(h), c1(h), c0(h+1), c1(h+1), ...
                rank = tl.cumsum(eq0.to(tl.int32) + eq1.to(tl.int32), axis=0)
                rank0 = rank - eq1.to(tl.int32)
                sel0 = sel0 | (eq0 & (rank0 <= remaining))
                sel1 = sel1 | (eq1 & (rank <= remaining))
                remaining = 0

        d0 = tl.where(
            sel0 & movable0,
            tl.where(g0 > 0.0, -1, tl.where(g0 < 0.0, 1, 0)),
            0,
        ).to(tl.int32)
        d1 = tl.where(
            sel1 & movable1,
            tl.where(g1 > 0.0, -1, tl.where(g1 < 0.0, 1, 0)),
            0,
        ).to(tl.int32)

        packed = tl.load(
            votes4_ptr + row * stride_v4 + hcols, mask=mask, other=0x88
        ).to(tl.int32)
        v0 = (packed & 0x0F) - 8
        v1 = ((packed >> 4) & 0x0F) - 8

        v0_new = tl.maximum(-7, tl.minimum(7, v0 + d0))
        v1_new = tl.maximum(-7, tl.minimum(7, v1 + d1))

        need_pos0 = tl.where(z0 < 0, thresh_exit, thresh)
        need_pos1 = tl.where(z1 < 0, thresh_exit, thresh)
        need_neg0 = tl.where(z0 > 0, thresh_exit, thresh)
        need_neg1 = tl.where(z1 > 0, thresh_exit, thresh)
        p0 = v0_new >= need_pos0
        n0 = v0_new <= -need_neg0
        p1 = v1_new >= need_pos1
        n1 = v1_new <= -need_neg1
        f0 = p0 | n0
        f1 = p1 | n1

        z0_new = tl.maximum(
            -max_z, tl.minimum(max_z, z0 + tl.where(p0, 1, 0) - tl.where(n0, 1, 0))
        )
        z1_new = tl.maximum(
            -max_z, tl.minimum(max_z, z1 + tl.where(p1, 1, 0) - tl.where(n1, 1, 0))
        )

        v0_out = tl.where(f0, 0, v0_new) + 8
        v1_out = tl.where(f1, 0, v1_new) + 8
        packed_out = (v0_out & 0x0F) | ((v1_out & 0x0F) << 4)
        n_flip = tl.sum(
            tl.where(mask & (z0_new != z0), 1, 0)
            + tl.where(mask & (z1_new != z1), 1, 0),
            axis=0,
        )
        tl.store(flip_count_ptr + row, n_flip)

        tl.store(z_ptr + row * stride_z + c0, z0_new.to(tl.int8), mask=mask)
        tl.store(z_ptr + row * stride_z + c1, z1_new.to(tl.int8), mask=mask)
        tl.store(votes4_ptr + row * stride_v4 + hcols, packed_out.to(tl.uint8), mask=mask)

    # ------------------------------------------------- column RMS EMA (TopK)
    @triton.jit
    def _vcol_partial_kernel(
        grad_ptr,
        partial_ptr,
        n_rows,
        n_cols,
        stride_g,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        rb = tl.program_id(0)
        cb = tl.program_id(1)
        cols = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        cmask = cols < n_cols
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        row0 = rb * BLOCK_R
        for i in tl.static_range(BLOCK_R):
            r = row0 + i
            m = cmask & (r < n_rows)
            g = tl.load(grad_ptr + r * stride_g + cols, mask=m, other=0.0).to(tl.float32)
            acc += g * g
        tl.store(partial_ptr + rb * n_cols + cols, acc, mask=cmask)

    @triton.jit
    def _vcol_finalize_kernel(
        partial_ptr,
        vcol_ptr,
        invc_ptr,
        n_rb,
        n_rows,
        n_cols,
        bc,
        BLOCK_C: tl.constexpr,
    ):
        cb = tl.program_id(0)
        cols = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        cmask = cols < n_cols
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for rb in range(0, n_rb):
            p = tl.load(partial_ptr + rb * n_cols + cols, mask=cmask, other=0.0).to(tl.float32)
            acc += p
        mean_sq = acc / n_rows
        v = tl.load(vcol_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
        v = v * 0.99 + mean_sq * 0.01
        tl.store(vcol_ptr + cols, v, mask=cmask)
        inv = 1.0 / tl.sqrt(tl.maximum(v / bc, 1e-16))
        tl.store(invc_ptr + cols, inv, mask=cmask)

    # ----------------------------------------------------------- scale update
    @triton.jit
    def _gamma_update_kernel(
        gamma_ptr,
        grad_gamma_ptr,
        lr,
        n_rows,
        BLOCK: tl.constexpr,
    ):
        offs = tl.arange(0, BLOCK)
        mask = offs < n_rows
        gg = tl.load(grad_gamma_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gamma_rms = tl.maximum(1e-8, tl.sum(tl.abs(gg), axis=0) / n_rows)
        gam = tl.load(gamma_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        step = tl.maximum(-3.0, tl.minimum(3.0, gg / gamma_rms))
        gam_new = tl.maximum(1e-4, tl.minimum(2.0, gam - lr * 0.5 * gam * step))
        tl.store(gamma_ptr + offs, gam_new, mask=mask)

    # -------------------------------------------------------- fused norm+quant
    @triton.jit
    def _norm_quant_fwd_kernel(
        x_ptr,
        q_ptr,
        n_cols,
        eps,
        stride_x,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        ms = tl.sum(tl.where(mask, x * x, 0.0), axis=0) / n_cols
        r = tl.rsqrt(ms + eps)
        z = x * r
        amax = tl.max(tl.where(mask, tl.abs(z), 0.0), axis=0)
        scale = 127.0 / tl.maximum(amax, 1e-5)
        q = _libdevice.rint(z * scale)
        q = tl.maximum(-128.0, tl.minimum(127.0, q)) / scale
        tl.store(q_ptr + row * stride_x + cols, q.to(q_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _norm_quant_bwd_kernel(
        x_ptr,
        g_ptr,
        dx_ptr,
        n_cols,
        eps,
        stride_x,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        ms = tl.sum(tl.where(mask, x * x, 0.0), axis=0) / n_cols
        r = tl.rsqrt(ms + eps)
        dot = tl.sum(tl.where(mask, g * x, 0.0), axis=0)
        dx = r * (g - x * (r * r / n_cols) * dot)
        tl.store(dx_ptr + row * stride_x + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


# --------------------------------------------------------------------- wrappers
def triton_lut_decode(
    z_int: torch.Tensor,
    lut_3: torch.Tensor,
    gamma: torch.Tensor,
    active_planes: int = 3,
    beta1: float = 1.0,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    out_features, in_features = z_int.shape
    out_dtype = out_dtype or gamma.dtype
    out = torch.empty((out_features, in_features), device=z_int.device, dtype=out_dtype)
    n_el = out_features * in_features
    _lut_decode_kernel[(triton.cdiv(n_el, 1024),)](
        z_int,
        lut_3,
        gamma,
        out,
        n_el,
        in_features,
        active_planes,
        float(beta1),
        BLOCK=1024,
    )
    return out


_VCOL_BLOCK_R = 32
_VCOL_BLOCK_C = 128


def triton_vcol_update(
    grad_w: torch.Tensor,
    v_col: torch.Tensor,
    inv_c: torch.Tensor,
    partial: torch.Tensor,
    bc: float,
) -> None:
    """Two-launch fused column RMS EMA update for PTPT-TopK.

    Replaces the ~10 small PyTorch kernels (square, mean, mul_, add_, clamp,
    rsqrt) that otherwise dominate the per-step TopK update latency.
    """
    rows, cols = grad_w.shape
    n_rb = triton.cdiv(rows, _VCOL_BLOCK_R)
    _vcol_partial_kernel[(n_rb, triton.cdiv(cols, _VCOL_BLOCK_C))](
        grad_w,
        partial,
        rows,
        cols,
        grad_w.stride(0),
        BLOCK_R=_VCOL_BLOCK_R,
        BLOCK_C=_VCOL_BLOCK_C,
    )
    _vcol_finalize_kernel[(triton.cdiv(cols, _VCOL_BLOCK_C),)](
        partial,
        v_col,
        inv_c,
        n_rb,
        rows,
        cols,
        float(bc),
        BLOCK_C=_VCOL_BLOCK_C,
    )


def triton_topk_gamma_vote_step(
    grad_w: torch.Tensor,
    votes: torch.Tensor,
    z_int: torch.Tensor,
    lut_3: torch.Tensor,
    gamma: torch.Tensor,
    inv_c: torch.Tensor,
    grad_gamma_buf: torch.Tensor,
    lr: float,
    k_target: int,
    thresh: int,
    max_z: int,
    active_planes: int,
    beta1: float,
    *,
    flip_count_buf: torch.Tensor,
    thresh_exit: int | None = None,
    movable_only: bool = False,
    n_bisect: int = 12,
    calr: bool = False,
    calr_gate: float = 0.0,
    thr_scale: torch.Tensor | None = None,
    urgency: bool = False,
    urgency_eta: float = 0.0,
    pzdr: bool = False,
    rev_count_buf: torch.Tensor | None = None,
    disarm_count_buf: torch.Tensor | None = None,
) -> None:
    out_features, in_features = z_int.shape
    block_n = _next_power_of_2(in_features)
    if thresh_exit is None:
        thresh_exit = thresh
    if thr_scale is None:
        thr_scale = torch.ones(in_features, dtype=torch.float32, device=z_int.device)
    if rev_count_buf is None:
        rev_count_buf = torch.zeros(out_features, dtype=torch.int32, device=z_int.device)
    if disarm_count_buf is None:
        disarm_count_buf = torch.zeros(
            out_features, dtype=torch.int32, device=z_int.device
        )
    _topk_update_kernel[(out_features,)](
        grad_w,
        votes,
        z_int,
        lut_3,
        inv_c,
        thr_scale,
        grad_gamma_buf,
        flip_count_buf,
        in_features,
        int(k_target),
        int(thresh),
        int(thresh_exit),
        int(max_z),
        active_planes,
        float(beta1),
        bool(movable_only),
        bool(calr),
        float(calr_gate),
        bool(urgency),
        float(urgency_eta),
        bool(pzdr),
        rev_count_buf,
        disarm_count_buf,
        grad_w.stride(0),
        votes.stride(0),
        z_int.stride(0),
        BLOCK_N=block_n,
        N_BISECT=int(n_bisect),
        num_warps=16 if (block_n >= 4096 or (block_n >= 2048 and out_features <= 1024)) else 4,
    )
    _gamma_update_kernel[(1,)](
        gamma,
        grad_gamma_buf,
        float(lr),
        out_features,
        BLOCK=_next_power_of_2(out_features),
    )


def triton_4bit_gamma_vote_step(
    grad_w: torch.Tensor,
    votes_4bit: torch.Tensor,
    z_int: torch.Tensor,
    lut_3: torch.Tensor,
    gamma: torch.Tensor,
    grad_gamma_buf: torch.Tensor,
    lr: float,
    k_target: int,
    thresh: int,
    max_z: int,
    active_planes: int,
    beta1: float,
    *,
    flip_count_buf: torch.Tensor,
    thresh_exit: int | None = None,
    movable_only: bool = False,
    n_bisect: int = 12,
) -> None:
    out_features, in_features = z_int.shape
    n_half = in_features // 2
    block_h = _next_power_of_2(n_half)
    if thresh_exit is None:
        thresh_exit = thresh
    _4bit_update_kernel[(out_features,)](
        grad_w,
        votes_4bit,
        z_int,
        lut_3,
        grad_gamma_buf,
        flip_count_buf,
        n_half,
        int(k_target),
        int(thresh),
        int(thresh_exit),
        int(max_z),
        active_planes,
        float(beta1),
        bool(movable_only),
        grad_w.stride(0),
        votes_4bit.stride(0),
        z_int.stride(0),
        BLOCK_H=block_h,
        N_BISECT=int(n_bisect),
        num_warps=16 if (block_h >= 4096 or (block_h >= 2048 and out_features <= 1024)) else 4,
    )
    _gamma_update_kernel[(1,)](
        gamma,
        grad_gamma_buf,
        float(lr),
        out_features,
        BLOCK=_next_power_of_2(out_features),
    )


def triton_norm_quant_forward(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    c = x.shape[-1]
    x2 = x.reshape(-1, c)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    out = torch.empty_like(x2)
    rows = x2.shape[0]
    _norm_quant_fwd_kernel[(rows,)](
        x2,
        out,
        c,
        float(eps),
        x2.stride(0),
        BLOCK_N=_next_power_of_2(c),
    )
    return out.view_as(x)


def triton_norm_quant_backward(
    grad_out: torch.Tensor, x: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    c = x.shape[-1]
    x2 = x.reshape(-1, c).contiguous()
    g2 = grad_out.reshape(-1, c)
    if not g2.is_contiguous():
        g2 = g2.contiguous()
    dx = torch.empty_like(x2)
    rows = x2.shape[0]
    _norm_quant_bwd_kernel[(rows,)](
        x2,
        g2,
        dx,
        c,
        float(eps),
        x2.stride(0),
        BLOCK_N=_next_power_of_2(c),
    )
    return dx.view_as(x)
