"""Annealing schedules for progressive trit-plane collapse (K=3 -> 2 -> 1)."""


def annealing_schedule(progress: float, early: bool = False) -> tuple[float, float]:
    """
    Return (beta1, beta2) in [0.0, 1.0] for the training progress in [0, 1].

    Default schedule (early=False):
      - [0.00, 0.30]: beta2=1, beta1=1 (full 3-plane, 27-level balanced ternary)
      - [0.30, 0.55]: beta2 decays 1 -> 0 (collapses to 2 planes at 55%)
      - [0.55, 0.85]: beta1 decays 1 -> 0 (collapses to 1 plane at 85%)
      - [0.85, 1.00]: beta2=0, beta1=0 (pure 1.58-bit ternary fine-tuning)
    """
    if early:
        b2_start, b2_end = 0.20, 0.35
        b1_start, b1_end = 0.35, 0.60
    else:
        b2_start, b2_end = 0.30, 0.55
        b1_start, b1_end = 0.55, 0.85

    if progress < b2_start:
        beta2 = 1.0
    elif progress < b2_end:
        beta2 = 1.0 - (progress - b2_start) / (b2_end - b2_start)
    else:
        beta2 = 0.0

    if progress < b1_start:
        beta1 = 1.0
    elif progress < b1_end:
        beta1 = 1.0 - (progress - b1_start) / (b1_end - b1_start)
    else:
        beta1 = 0.0

    return max(0.0, beta1), max(0.0, beta2)
