"""Shared MiniBitGPT backbone for all training methods.

The topology is intentionally identical to the original PTPT research code so
that new runs remain comparable with the published results: token + learned
position embeddings, pre-RMSNorm attention (no bias) and a 4x SiLU FFN, tied
LM head.  Every ternary layer performs RMSNorm + INT8 activation quantization
internally; this shared backbone therefore keeps the external pre-norm blocks
as well, for all methods alike.  See README.md ("Fidelity notes").
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bitnet import BitLinear
from .layers import PTPT4BitLinear, PTPTTopKLinear
from .tbp import TBPLinear

FULL_PRECISION_METHODS = ("bf16", "fp32")
DISCRETE_METHODS = ("ptpt_topk", "ptpt_4bit", "tbp_votes")
ALL_METHODS = (
    "ptpt_topk",
    "ptpt_4bit",
    "tbp_votes",
    "bitnet_ste",
    "bf16",
    "fp32",
)

METHOD_DESCRIPTIONS = {
    "ptpt_topk": "PTPT-TopK: K=3->2->1 balanced ternary + int8 top-k vote counters",
    "ptpt_4bit": "PTPT-4Bit: K=3->2->1 balanced ternary + packed 4-bit vote counters",
    "tbp_votes": "TBP Algorithm 1: 2-bit ternary + packed 4/5/6-bit counters, in-backward",
    "bitnet_ste": "BitNet b1.58 official STE: full-precision master weights, per-tensor absmean",
    "bf16": "Full-precision nn.Linear baseline under bf16 autocast",
    "fp32": "Full-precision nn.Linear baseline (alias of bf16; set --no-bf16 for fp32)",
}


def make_linear(
    in_features: int,
    out_features: int,
    method: str,
    *,
    bias: bool = False,
    top_k_frac: float = 0.25,
    n_bisect: int = 12,
    use_triton: bool = True,
    update_in_backward: bool = True,
    num_planes: int = 3,
    tbp_bits: int = 4,
    tbp_threshold: int | None = None,
    tbp_k_frac: float = 0.005,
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
) -> nn.Module:
    if method in FULL_PRECISION_METHODS:
        return nn.Linear(in_features, out_features, bias=bias)
    if method == "bitnet_ste":
        return BitLinear(in_features, out_features, bias=bias)
    if method == "tbp_votes":
        return TBPLinear(
            in_features,
            out_features,
            bias=bias,
            counter_bits=tbp_bits,
            threshold=tbp_threshold,
            k_frac=tbp_k_frac,
            use_triton=use_triton,
            update_in_backward=update_in_backward,
        )
    if method == "ptpt_topk":
        if bias:
            raise ValueError("PTPT layers are bias-free")
        return PTPTTopKLinear(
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
    if method == "ptpt_4bit":
        if bias:
            raise ValueError("PTPT layers are bias-free")
        if fs_rank:
            raise ValueError("PTPT-FS is currently implemented for PTPTTopKLinear only")
        if pzdr:
            raise ValueError("ptpt_pzdr is implemented for ptpt_topk only")
        return PTPT4BitLinear(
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
            curv_thresh=curv_thresh,
            curv_alpha=curv_alpha,
            urgency=urgency,
            urgency_eta=urgency_eta,
        )
    raise ValueError(f"Unknown method: {method}")


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, method: str, layer_kwargs: dict | None = None):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        kw = dict(layer_kwargs or {})
        self.qkv = make_linear(dim, 3 * dim, method, **kw)
        self.proj = make_linear(dim, dim, method, **kw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=True)
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, method: str, layer_kwargs: dict | None = None):
        super().__init__()
        self.ln1 = nn.RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, n_heads, method, layer_kwargs)
        self.ln2 = nn.RMSNorm(dim)
        kw = dict(layer_kwargs or {})
        self.ff1 = make_linear(dim, 4 * dim, method, **kw)
        self.ff2 = make_linear(4 * dim, dim, method, **kw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.ff2(F.silu(self.ff1(self.ln2(x))))


class MiniBitGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        method: str,
        dim: int = 384,
        depth: int = 6,
        n_heads: int = 6,
        max_seq_len: int = 256,
        **layer_kwargs,
    ):
        super().__init__()
        if method not in ALL_METHODS:
            raise ValueError(f"Unknown method: {method}")
        if max_seq_len < 1:
            raise ValueError("max_seq_len must be positive")
        self.vocab_size = int(vocab_size)
        self.method = method
        self.dim = int(dim)
        self.depth = int(depth)
        self.n_heads = int(n_heads)
        self.max_seq_len = int(max_seq_len)

        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(max_seq_len, dim)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        kw = {k: v for k, v in layer_kwargs.items() if v is not None}
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, n_heads, method, kw) for _ in range(depth)]
        )
        self.ln_f = nn.RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, T = idx.shape
        if T > self.max_seq_len:
            raise ValueError(f"sequence length {T} exceeds max_seq_len {self.max_seq_len}")
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.ln_f(x))


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total weight parameters and trainable continuous parameters.

    Ternary weights stored as buffers (PTPT ``z_int`` / TBP packed ternary
    weights) and PTPT per-row gammas are included in ``total`` so model sizes
    are comparable across methods.  ``trainable`` is the count of ordinary
    autograd parameters (embeddings, norms, biases and BitNet masters).
    """
    params = list(model.parameters())
    total = sum(p.numel() for p in params)
    trainable = sum(p.numel() for p in params if p.requires_grad)
    for m in model.modules():
        if isinstance(m, (PTPTTopKLinear, PTPT4BitLinear)):
            total += int(m.z_int.numel()) + int(m.gamma.numel())
        elif isinstance(m, TBPLinear):
            total += int(m.out_features * m.in_features) + int(m.scale.numel())
    return {"total": int(total), "trainable": int(trainable)}
