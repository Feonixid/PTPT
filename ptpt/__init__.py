"""PTPT v2: clean, Triton-optimised master-free ternary training.

Includes progressive balanced-ternary PTPT layers, a faithful packed-state
implementation of Ternary Backpropagation (TBP), official BitNet b1.58 STE
baselines, shared language-model code, and a single CLI runner.
"""

from .activations import norm_quant_int8, quantize_activations_int8, rms_norm
from .annealing import AdaptiveAnnealer, AnnealConfig, SCHEDULES, annealing_schedule
from .bitnet import BitLinear, activation_quant, weight_quant
from .layers import PTPT4BitLinear, PTPTTopKLinear, decompose_balanced_ternary
from .packing import (
    pack_counters,
    pack_ternary,
    packed_words,
    unpack_counters,
    unpack_ternary,
)
from .tbp import TBPLinear

__all__ = [
    "RMSNorm",
    "activation_quant",
    "weight_quant",
    "BitLinear",
    "TBPLinear",
    "PTPTTopKLinear",
    "PTPT4BitLinear",
    "decompose_balanced_ternary",
    "AnnealConfig",
    "SCHEDULES",
    "annealing_schedule",
    "AdaptiveAnnealer",
    "norm_quant_int8",
    "quantize_activations_int8",
    "rms_norm",
    "pack_ternary",
    "unpack_ternary",
    "pack_counters",
    "unpack_counters",
    "packed_words",
]


def __getattr__(name):
    # Imported lazily so the package import does not pull in module code twice.
    if name == "RMSNorm":
        from .bitnet import RMSNorm

        return RMSNorm
    raise AttributeError(name)
