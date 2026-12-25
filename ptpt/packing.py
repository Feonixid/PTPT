"""Bit packing for TBP ternary weights (2-bit) and signed counters (4/5/6-bit).

All packed buffers are stored as signed ``int32`` words whose bit pattern is
interpreted as unsigned 32-bit little-endian fields.  The helpers below are
pure PyTorch and run on CPU or CUDA.

TBP state layout (paper Table 1 / Appendix A):
  * ternary weights: 16 weights per 32-bit word, 2 bits each, W + 1 in {0,1,2};
  * counters: 32 // bits counters per 32-bit word, encoded as c + 2**(bits-1).
    Because counters reset when |c| reaches T, they only store
    c in [-(T-1), T-1], never needing the unused all-zero field.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_U32_MASK = 0xFFFFFFFF
_SIGN32 = 0x80000000
_WRAP32 = 0x100000000


def _to_unsigned(word: torch.Tensor) -> torch.Tensor:
    """Reinterpret signed int32 words as integer values in [0, 2**32)."""
    return word.to(torch.int64) & _U32_MASK


def _to_signed32(values: torch.Tensor) -> torch.Tensor:
    """Convert integer values in [0, 2**32) to wrapped signed int32."""
    values = values.to(torch.int64)
    values = torch.where(values >= _SIGN32, values - _WRAP32, values)
    return values.to(torch.int32)


def ternary_bits(w: torch.Tensor) -> torch.Tensor:
    """Encode ternary weights {-1,0,+1} as 2-bit unsigned {0,1,2}."""
    return (w.to(torch.int64) + 1).clamp_(0, 2)


def pack_ternary(w: torch.Tensor) -> torch.Tensor:
    """Pack ``w`` (R, C) with values in {-1,0,+1} into int32 (R, ceil(C/16))."""
    if w.ndim != 2:
        raise ValueError("pack_ternary expects a 2-D tensor")
    if w.dtype.is_floating_point:
        raise TypeError("pack_ternary expects integer ternary weights")
    if w.numel() and ((w < -1).any() or (w > 1).any()):
        raise ValueError("pack_ternary values must be in {-1, 0, +1}")
    rows, cols = w.shape
    per_word = 16
    n_words = (cols + per_word - 1) // per_word
    pad = n_words * per_word - cols
    # Padding uses encoding 0 (i.e. -1) but is never read back.
    wp = F.pad(w.to(torch.int64), (0, pad), value=-1).reshape(rows, n_words, per_word)
    bits = (wp + 1).clamp_(0, 2)
    word = torch.zeros((rows, n_words), dtype=torch.int64, device=w.device)
    for i in range(per_word):
        word |= (bits[..., i] & 0x3) << (2 * i)
    return _to_signed32(word)


def unpack_ternary(packed: torch.Tensor, n_cols: int) -> torch.Tensor:
    """Unpack int32 (R, W) words into int8 ternary weights (R, n_cols)."""
    if packed.ndim != 2:
        raise ValueError("unpack_ternary expects a 2-D tensor")
    rows, _ = packed.shape
    per_word = 16
    n_words = (n_cols + per_word - 1) // per_word
    if packed.shape[1] < n_words:
        raise ValueError("packed weight buffer is too small for n_cols")
    word = _to_unsigned(packed[:, :n_words])
    fields = torch.empty((rows, n_words, per_word), dtype=torch.int64, device=packed.device)
    for i in range(per_word):
        f = (word >> (2 * i)) & 0x3
        # Code 3 is reserved; map it to 0 so corrupt state cannot create +2.
        fields[..., i] = torch.where(f == 3, 0, f - 1)
    return fields.reshape(rows, n_words * per_word)[:, :n_cols].to(torch.int8)


def pack_counters(counters: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack signed counters (R, C) into int32 words.

    ``bits`` is 4, 5, or 6.  Valid counter range is
    ``[-(2**(bits-1)-1), 2**(bits-1)-1]`` (T <= 2**(bits-1)).
    """
    if bits not in (4, 5, 6):
        raise ValueError("bits must be 4, 5, or 6")
    if counters.ndim != 2:
        raise ValueError("pack_counters expects a 2-D tensor")
    if counters.dtype.is_floating_point:
        raise TypeError("pack_counters expects integer counters")
    rows, cols = counters.shape
    per_word = 32 // bits
    bias = 1 << (bits - 1)
    limit = bias - 1
    if counters.numel() and ((counters < -limit).any() or (counters > limit).any()):
        raise ValueError(f"counters out of range [-{limit}, {limit}] for {bits}-bit storage")
    n_words = (cols + per_word - 1) // per_word
    pad = n_words * per_word - cols
    cp = F.pad(counters.to(torch.int64), (0, pad), value=0).reshape(rows, n_words, per_word)
    fields = (cp + bias) & ((1 << bits) - 1)
    word = torch.zeros((rows, n_words), dtype=torch.int64, device=counters.device)
    for i in range(per_word):
        word |= (fields[..., i] & ((1 << bits) - 1)) << (i * bits)
    return _to_signed32(word)


def unpack_counters(packed: torch.Tensor, n_cols: int, bits: int) -> torch.Tensor:
    """Unpack int32 counter words into int16 counters (R, n_cols)."""
    if bits not in (4, 5, 6):
        raise ValueError("bits must be 4, 5, or 6")
    if packed.ndim != 2:
        raise ValueError("unpack_counters expects a 2-D tensor")
    rows, _ = packed.shape
    per_word = 32 // bits
    bias = 1 << (bits - 1)
    mask = (1 << bits) - 1
    n_words = (n_cols + per_word - 1) // per_word
    if packed.shape[1] < n_words:
        raise ValueError("packed counter buffer is too small for n_cols")
    word = _to_unsigned(packed[:, :n_words])
    fields = torch.empty((rows, n_words, per_word), dtype=torch.int64, device=packed.device)
    for i in range(per_word):
        fields[..., i] = ((word >> (i * bits)) & mask) - bias
    return fields.reshape(rows, n_words * per_word)[:, :n_cols].to(torch.int16)


def packed_words(n_cols: int, bits: int) -> int:
    """Number of 32-bit words per row for ``n_cols`` items."""
    per_word = 32 // bits
    return (n_cols + per_word - 1) // per_word
