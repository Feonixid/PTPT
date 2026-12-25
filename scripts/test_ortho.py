"""CPU unit tests for PTPT-Ortho-Auto (decoupled spectral-orthogonalized voting)."""

from __future__ import annotations

import pytest
import torch

from ptpt.config import ExperimentConfig, validate_config
from ptpt.layers import PTPTTopKLinear, newton_schulz_ortho


def test_newton_schulz_flattens_spectrum():
    torch.manual_seed(0)
    u = torch.randn(64, 4)
    v = torch.randn(4, 32)
    g = u @ v * 10.0 + torch.randn(64, 32) * 0.2
    s_raw = torch.linalg.svdvals(g)
    g_orth, alpha, _ = newton_schulz_ortho(g, steps=5)
    assert alpha == 1.0
    assert g_orth.shape == g.shape
    assert g_orth.dtype == torch.float32
    assert torch.isfinite(g_orth).all()
    s_orth = torch.linalg.svdvals(g_orth)
    cond_raw = float(s_raw[0] / s_raw[-1].clamp(min=1e-8))
    cond_orth = float(s_orth[0] / s_orth[-1].clamp(min=1e-8))
    assert cond_orth < cond_raw / 10.0


def test_newton_schulz_handles_both_orientations():
    torch.manual_seed(1)
    for shape in ((16, 48), (48, 16), (32, 32)):
        g = torch.randn(*shape)
        out, _, _ = newton_schulz_ortho(g, steps=3)
        assert out.shape == shape
        assert torch.isfinite(out).all()


def test_ortho_preserves_raw_gamma_col_scale_and_vcol_with_pre_vcol():
    torch.manual_seed(7)
    base = PTPTTopKLinear(
        64, 32, num_planes=1, use_col_scale=True, use_triton=False, ortho_steps=0
    )
    orth = PTPTTopKLinear(
        64,
        32,
        num_planes=1,
        use_col_scale=True,
        use_triton=False,
        ortho_steps=2,
        ortho_blend=0.5,
        ortho_eff_rank_thresh=0.05,
        ortho_pre_vcol=True,
        ortho_gate_every=16,
    )
    orth.load_state_dict(base.state_dict())
    g = torch.randn(32, 64)
    base._apply_update(g, 0.02)
    orth._apply_update(g, 0.02)
    assert torch.allclose(base.gamma, orth.gamma, atol=1e-7)
    assert torch.allclose(base.col_scale, orth.col_scale, atol=1e-7)
    # Decoupled v_col must track raw gradient exactly.
    assert torch.allclose(base.v_col, orth.v_col, atol=1e-7)
    assert base.persistent_state_bytes() == orth.persistent_state_bytes()


def test_ortho_config_validation():
    cfg = ExperimentConfig(
        methods=["ptpt_topk"],
        ptpt_ortho_steps=2,
        ptpt_ortho_blend=0.5,
        ptpt_ortho_eff_rank_thresh=0.025,
        ptpt_ortho_pre_vcol=True,
        ptpt_ortho_gate_every=16,
    )
    validate_config(cfg)

    with pytest.raises(ValueError, match="ptpt_ortho_steps"):
        validate_config(ExperimentConfig(methods=["ptpt_topk"], ptpt_ortho_steps=11))

    with pytest.raises(ValueError, match="ptpt_ortho_steps"):
        validate_config(ExperimentConfig(methods=["ptpt_topk"], ptpt_ortho_steps=-1))

    with pytest.raises(ValueError, match="ptpt_topk only"):
        validate_config(ExperimentConfig(methods=["ptpt_4bit"], ptpt_ortho_steps=5))

    with pytest.raises(ValueError, match="ptpt_ortho_blend"):
        validate_config(ExperimentConfig(methods=["ptpt_topk"], ptpt_ortho_blend=0.0))

    with pytest.raises(ValueError, match="ptpt_ortho_eff_rank_thresh"):
        validate_config(
            ExperimentConfig(methods=["ptpt_topk"], ptpt_ortho_eff_rank_thresh=1.5)
        )

    with pytest.raises(ValueError, match="ptpt_ortho_gate_every"):
        validate_config(ExperimentConfig(methods=["ptpt_topk"], ptpt_ortho_gate_every=0))


def test_ortho_eff_rank_gate_discriminates_low_rank_vs_noise():
    torch.manual_seed(3)
    g_low = torch.randn(64, 2) @ torch.randn(2, 64)
    o_low, a_low, r_low = newton_schulz_ortho(
        g_low, steps=5, blend=1.0, eff_rank_thresh=0.15
    )
    assert a_low > 0.5 and r_low is not None and r_low < 0.08
    assert not torch.allclose(o_low, g_low)

    g_noise = torch.randn(64, 64)
    o_noise, a_noise, r_noise = newton_schulz_ortho(
        g_noise, steps=5, blend=1.0, eff_rank_thresh=0.15
    )
    assert a_noise == 0.0 and r_noise is not None and r_noise > 0.3
    assert torch.allclose(o_noise, g_noise)


def test_ortho_blend_interpolates_smoothly():
    torch.manual_seed(5)
    g = torch.randn(64, 4) @ torch.randn(4, 32)
    g_hat = g / g.norm()
    o_full, _, _ = newton_schulz_ortho(g, steps=5, blend=1.0)
    o_half, _, _ = newton_schulz_ortho(g, steps=5, blend=0.5)
    assert torch.isfinite(o_half).all()
    cos_full = float((o_full * g_hat).sum() / o_full.norm())
    cos_half = float((o_half * g_hat).sum() / o_half.norm())
    assert cos_half > cos_full
