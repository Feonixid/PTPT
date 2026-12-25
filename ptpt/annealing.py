"""Annealing schedules for progressive balanced-ternary plane collapse K=3->2->1."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class AnnealConfig:
    name: str = "default"
    b2_start: float = 0.30
    b2_end: float = 0.55
    b1_start: float = 0.55
    b1_end: float = 0.85


SCHEDULES: dict[str, AnnealConfig] = {
    "default": AnnealConfig("default", 0.30, 0.55, 0.55, 0.85),
    "early": AnnealConfig("early", 0.20, 0.35, 0.35, 0.60),
    "late": AnnealConfig("late", 0.35, 0.65, 0.65, 0.90),
}


def annealing_schedule(
    progress: float,
    schedule: str = "default",
    *,
    early: bool = False,
    late: bool = False,
) -> tuple[float, float]:
    """Return (beta1, beta2) for training progress in [0, 1].

    beta2 anneals 1 -> 0 over [b2_start, b2_end] (K=3 -> 2 collapse at b2_end);
    beta1 anneals 1 -> 0 over [b1_start, b1_end] (K=2 -> 1 collapse at b1_end).
    """
    p = min(1.0, max(0.0, float(progress)))
    if early:
        schedule = "early"
    elif late:
        schedule = "late"
    cfg = SCHEDULES.get(schedule, SCHEDULES["default"])

    if p < cfg.b2_start:
        beta2 = 1.0
    elif p < cfg.b2_end:
        beta2 = 1.0 - (p - cfg.b2_start) / (cfg.b2_end - cfg.b2_start)
    else:
        beta2 = 0.0

    if p < cfg.b1_start:
        beta1 = 1.0
    elif p < cfg.b1_end:
        beta1 = 1.0 - (p - cfg.b1_start) / (cfg.b1_end - cfg.b1_start)
    else:
        beta1 = 0.0

    return max(0.0, beta1), max(0.0, beta2)


class AdaptiveAnnealer:
    """Loss-adaptive progressive plane annealer (cosine collapse on plateau).

    Kept from the original PTPT research code; ``--schedule adaptive`` selects
    this instead of a fixed progress schedule.
    """

    def __init__(self, total_steps: int, finish_at: float = 0.92):
        self.total_steps = max(1, total_steps)
        self.finish_at = finish_at
        self.loss_fast = None
        self.loss_slow = None
        self.stage = 3
        self.b2_start = None
        self.b2_end = None
        self.b1_start = None
        self.b1_end = None

    def step(self, step_idx: int, loss_val: float) -> tuple[float, float]:
        p = (step_idx - 1) / max(1, self.total_steps - 1)
        if self.loss_fast is None:
            self.loss_fast = loss_val
            self.loss_slow = loss_val
        else:
            self.loss_fast = 0.95 * self.loss_fast + 0.05 * loss_val
            self.loss_slow = 0.995 * self.loss_slow + 0.005 * loss_val

        rel_improve = (self.loss_slow - self.loss_fast) / max(1e-6, self.loss_slow)

        if self.b2_start is None and ((p >= 0.35 and rel_improve < 0.008) or p >= 0.55):
            self.b2_start = p
            self.b2_end = min(0.75, p + 0.22)

        if self.b2_end is not None and self.b1_start is None:
            if (p >= self.b2_end and rel_improve < 0.005) or p >= 0.72:
                self.b1_start = p
                self.b1_end = max(p + 0.08, self.finish_at)

        def cos_decay(start, end):
            if start is None or p < start:
                return 1.0
            if p >= end:
                return 0.0
            t = (p - start) / max(1e-6, end - start)
            return 0.5 * (1.0 + math.cos(math.pi * t))

        return cos_decay(self.b1_start, self.b1_end), cos_decay(self.b2_start, self.b2_end)
