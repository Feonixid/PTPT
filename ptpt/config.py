"""Experiment configuration dataclasses, JSON config loading, and validation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .data import canonical_dataset
from .models import ALL_METHODS, DISCRETE_METHODS


@dataclass
class ExperimentConfig:
    # experiment matrix
    methods: list[str] = field(default_factory=lambda: ["ptpt_topk"])
    seeds: list[int] = field(default_factory=lambda: [42])
    datasets: list[str] = field(default_factory=lambda: ["tinystories"])

    # optimization / model
    steps: int = 3000
    dim: int = 384
    depth: int = 6
    heads: int = 6
    batch_size: int = 32
    grad_accum: int = 1
    seq_len: int = 256
    lr_adam: float = 6e-4
    lr_disc: float = 0.03
    bf16: bool = True
    schedule: str = "default"
    # Old-protocol per-block schedule stagger: block b uses progress +
    # (b/(depth-1)-0.5)*ptpt_stagger_frac (0 disables; legacy used 0.12).
    ptpt_stagger_frac: float = 0.0
    eval_every: int = 250
    eval_batches: int = 20

    # PTPT-specific
    ptpt_top_k_frac: float = 0.25
    ptpt_n_bisect: int = 12
    ptpt_in_backward: bool = True
    num_planes: int = 3
    # Elastic PTPT options (off by default -> exact PTPT-TopK/TopK-4Bit):
    # fraction of layers whose 2nd trit plane is protected from the K=2->1
    # collapse using an online first-order sensitivity score, and optional
    # cosine decay of the top-k vote fraction.
    ptpt_protect_frac: float = 0.0
    ptpt_top_k_frac_end: float | None = None
    # Final active plane count: 1 = standard 1.58-bit PTPT, 2/3 keep the
    # coarser planes (a quality/bit-budget frontier, not standard 1.58-bit).
    ptpt_final_planes: int = 1
    # PTPT column-scaled variant: W = gamma_row * Z * col_scale_col, where the
    # column vector is learned master-free, RMS-normalized to 1 each step, and
    # its global scale is folded into gamma.  Default False preserves PTPT.
    ptpt_col_scale: bool = False
    # PTPT-CALR (counter-as-latent-residual): at K=1 use the bounded fractional
    # training code q = clip(z + votes / round(T_K1), -1, 1) as the unit weight
    # in the training forward/backward and gamma/column-scale gradients, while
    # keeping all discrete updates on z/votes.  Evaluation and deployment still
    # use z only (exact 1.585-bit ternary weights); default False preserves PTPT.
    ptpt_calr: bool = False
    # Optional CALR gate g in [0, 1): suppress counter residuals until the
    # counter is within (1-g) of a flip, i.e. residual =
    # sign(v) * max(0, |v|/T - g) / (1-g).  g=0 is full CALR; g>0 keeps
    # continuity at flip boundaries while reducing noise away from them.
    ptpt_calr_gate: float = 0.0
    # Optional K=1 vote-threshold annealing (linearly interpolated over training
    # progress).  None preserves the natural thresholds T=16 (TopK) / T=7 (4bit).
    ptpt_k1_thresh_start: float | None = None
    ptpt_k1_thresh_end: float | None = None
    # Interpolation for the K=1 vote threshold: "linear", "cosine" (slow at
    # both ends), or "inv_lr" (threshold rises inversely to the AdamW cosine
    # multiplier, i.e. the discrete flip rate decays like the learning rate).
    ptpt_k1_thresh_schedule: str = "linear"
    # PTPT-FS: rank of low-rank positive multiplicative side scaling
    # W = gamma_r * col_j * z * exp(clamp((U V^T)_ij)).  0 disables it.
    ptpt_fs_rank: int = 0
    # AdamW learning-rate multiplier for the tiny PTPT-FS side factors U,V
    # (relative to lr_adam); keeps the log-scale sidecar from saturating fast.
    ptpt_fs_lr_scale: float = 0.25
    # PTPT v2.1 discrete-state controls (defaults reproduce the v2.0 update):
    # only vote for weights whose ternary state can move in the vote direction
    # (same support rule as TBP Algorithm 1; default False preserves old runs).
    ptpt_movable_only: bool = False
    # State-dependent K=1 flip thresholds: entering from 0 -> +/-1 uses
    # T*ptpt_thresh_enter_scale, leaving +/-1 -> 0 uses T*ptpt_thresh_exit_scale
    # (integer-rounded and clamped to the counter range; 1.0/1.0 is legacy).
    ptpt_thresh_enter_scale: float = 1.0
    ptpt_thresh_exit_scale: float = 1.0
    # Curvature-aware per-column vote thresholds (ptpt_topk only): scale each
    # input column j's flip threshold by clamp(e_j/mean(e), 1/16, 16)**alpha,
    # where e_j is the EMA of mean-square int8 activation energy (diagonal
    # Hessian proxy, recomputed from data, no persistent state).  alpha=0 or
    # False reproduces baseline PTPT exactly.
    ptpt_curv_thresh: bool = False
    ptpt_curv_alpha: float = 0.5
    # Counter-alignment-weighted top-k selection (ptpt_topk only): multiply
    # each weight's top-k score by
    #   clamp(1 + eta * clamp(votes / T, -1, 1) * (-sign g), 0, 2)
    # so weights whose existing vote counter agrees with the current vote
    # direction are preferred.  Uses the existing int8 counter only; eta=0 or
    # False reproduces baseline PTPT exactly.
    ptpt_urgency: bool = False
    ptpt_urgency_eta: float = 0.5
    # PTPT-PZDR (polarized-zero direct reversal) at K=1: an erased +/-1 weight
    # becomes an armed zero (training-only z code +2 = 0+, -2 = 0-) that
    # commits a direct sign reversal on the next concordant selected vote, or
    # disarms to a neutral zero with that vote counted on the next opposing
    # vote.  Armed zeros decode to weight 0 exactly (inference unchanged).
    # Default False preserves baseline PTPT.
    ptpt_pzdr: bool = False
    # PTPT-Ortho: run N quintic Newton-Schulz orthogonalization iterations on
    # the transient gradient matrix G before discrete top-k sign voting
    # (ptpt_topk only).  Zero extra persistent state, zero extra weight bits,
    # inference unchanged; continuous gamma/col_scale updates still use raw G.
    # 0 disables (exact baseline PTPT).
    ptpt_ortho_steps: int = 0
    # Fraction of planned training steps during which PTPT-Ortho stays active
    # (1.0 = always on; e.g. 0.15 uses Newton-Schulz for the high-SNR early
    # phase and hands off to raw gradients before isotropic noise dominates).
    ptpt_ortho_stop_frac: float = 1.0
    # Mixing coefficient in (0, 1] for residual spectral voting:
    # (1 - alpha) * g_hat + alpha * o_hat (1.0 = pure orthogonalized vote).
    ptpt_ortho_blend: float = 1.0
    # Horizon-invariant self-gating threshold on normalized effective rank
    # r_eff / min(m, n) in [0, 1]. 0 disables; e.g. 0.025 smoothly fades ortho
    # to 0 per layer as each layer's gradient leaves the low-rank high-SNR regime.
    ptpt_ortho_eff_rank_thresh: float = 0.0
    # Decouple v_col from Newton-Schulz: update v_col on raw G and orthogonalize
    # the column-preconditioned matrix G * inv_c (prevents scale shock on fadeout).
    ptpt_ortho_pre_vcol: bool = False
    # Recompute the effective-rank gate every N steps (default 1; 16 removes
    # ~94% of GPU->CPU sync overhead with negligible change to smooth r_norm).
    ptpt_ortho_gate_every: int = 1
    # Closed-loop per-layer flip-rate thermostat at K=1.  Every window steps the
    # layer's threshold (in log space, starting from *_init) is adjusted so its
    # observed fraction of weights that flip per step tracks
    # lr_disc * max(0.1, cos).  Optional target_scale calibrates the absolute
    # target rate; optional warmup discards flip windows through step <= warmup
    # so empty vote counters do not drive early threshold collapse.
    ptpt_flip_thermostat: bool = False
    ptpt_flip_thermostat_gain: float = 0.5
    ptpt_flip_thermostat_window: int = 100
    ptpt_flip_thermostat_init: float = 12.0
    ptpt_flip_target_scale: float = 1.0
    ptpt_flip_thermostat_warmup: int = 0

    # TBP-specific
    tbp_bits: int = 4
    tbp_threshold: int | None = None
    tbp_k: float = 0.005
    tbp_k_end: float | None = None

    # runtime / IO
    # Optional early stop that preserves the planned schedule horizon: progress
    # and LR still use ``steps`` so an eval at ``stop_step`` is an exact prefix
    # of the full run.  None runs all ``steps``.  Intended for cheap screens.
    stop_step: int | None = None
    data_sampling: str = "random"
    use_triton: bool = True
    device: str = "auto"
    data_dir: str | None = None
    data_file: str | None = None
    out: str = "results/run.json"
    overwrite: bool = False


# Fields that are experiment-level and not stored in an individual run's config.
_EXPERIMENT_ONLY_FIELDS = {"methods", "seeds", "datasets", "out", "overwrite", "data_dir", "data_file"}


def _dedupe(items):
    seen = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def validate_config(cfg: ExperimentConfig) -> ExperimentConfig:
    if not cfg.methods:
        raise ValueError("At least one method is required")
    for m in cfg.methods:
        if m not in ALL_METHODS:
            raise ValueError(f"Unknown method {m!r}; choose from {list(ALL_METHODS)}")
    if not cfg.seeds:
        raise ValueError("At least one seed is required")
    if not cfg.datasets:
        raise ValueError("At least one dataset is required")
    # Duplicate entries would otherwise re-run identical run keys.
    cfg.methods = _dedupe(list(cfg.methods))
    cfg.seeds = _dedupe([int(s) for s in cfg.seeds])
    cfg.datasets = _dedupe([canonical_dataset(d) for d in cfg.datasets])
    if cfg.steps < 1:
        raise ValueError("steps must be >= 1")
    if cfg.stop_step is not None and not (1 <= int(cfg.stop_step) <= cfg.steps):
        raise ValueError("stop_step must be None or in [1, steps]")
    if cfg.dim < 1 or cfg.depth < 1 or cfg.heads < 1:
        raise ValueError("dim, depth, heads must be >= 1")
    if cfg.dim % cfg.heads != 0:
        raise ValueError("dim must be divisible by heads")
    if cfg.batch_size < 1 or cfg.grad_accum < 1 or cfg.seq_len < 2:
        raise ValueError("batch_size, grad_accum must be >= 1 and seq_len >= 2")
    if cfg.eval_every < 1 or cfg.eval_batches < 1:
        raise ValueError("eval_every and eval_batches must be >= 1")
    if cfg.schedule not in ("default", "early", "late", "adaptive"):
        raise ValueError("schedule must be default, early, late, or adaptive")
    if not (0.0 < cfg.ptpt_top_k_frac <= 1.0):
        raise ValueError("ptpt_top_k_frac must be in (0, 1]")
    if cfg.ptpt_top_k_frac_end is not None and not (0.0 < cfg.ptpt_top_k_frac_end <= 1.0):
        raise ValueError("ptpt_top_k_frac_end must be None or in (0, 1]")
    if not (0.0 <= cfg.ptpt_protect_frac < 1.0):
        raise ValueError("ptpt_protect_frac must be in [0, 1)")
    if cfg.ptpt_final_planes not in (1, 2, 3):
        raise ValueError("ptpt_final_planes must be 1, 2, or 3")
    if cfg.ptpt_final_planes > cfg.num_planes:
        raise ValueError("ptpt_final_planes cannot exceed num_planes")
    if not (0.0 <= float(cfg.ptpt_calr_gate) < 1.0):
        raise ValueError("ptpt_calr_gate must be in [0, 1)")
    if float(cfg.ptpt_calr_gate) != 0.0 and not cfg.ptpt_calr:
        raise ValueError("ptpt_calr_gate requires ptpt_calr=True")
    if cfg.ptpt_calr:
        if int(cfg.ptpt_final_planes) != 1:
            raise ValueError("ptpt_calr requires ptpt_final_planes == 1")
        if (
            abs(float(cfg.ptpt_thresh_enter_scale) - 1.0) > 1e-12
            or abs(float(cfg.ptpt_thresh_exit_scale) - 1.0) > 1e-12
        ):
            raise ValueError(
                "ptpt_calr requires ptpt_thresh_enter_scale == "
                "ptpt_thresh_exit_scale == 1.0"
            )
    for name in ("ptpt_k1_thresh_start", "ptpt_k1_thresh_end"):
        val = getattr(cfg, name)
        if val is not None and not (2.0 <= float(val) <= 100.0):
            raise ValueError(f"{name} must be None or in [2, 100]")
    if not (0 <= int(cfg.ptpt_fs_rank) <= 8):
        raise ValueError("ptpt_fs_rank must be in [0, 8]")
    if not (0.0 < float(cfg.ptpt_fs_lr_scale) <= 1.0):
        raise ValueError("ptpt_fs_lr_scale must be in (0, 1]")
    for name in ("ptpt_thresh_enter_scale", "ptpt_thresh_exit_scale"):
        val = float(getattr(cfg, name))
        if not (0.25 <= val <= 4.0):
            raise ValueError(f"{name} must be in [0.25, 4]")
    if not (0.0 <= float(cfg.ptpt_curv_alpha) <= 1.0):
        raise ValueError("ptpt_curv_alpha must be in [0, 1]")
    if cfg.ptpt_curv_thresh:
        if "ptpt_4bit" in cfg.methods:
            raise ValueError("ptpt_curv_thresh is implemented for ptpt_topk only")
        if cfg.ptpt_calr:
            raise ValueError("ptpt_curv_thresh is not compatible with ptpt_calr")
    if not (0.0 <= float(cfg.ptpt_urgency_eta) <= 1.0):
        raise ValueError("ptpt_urgency_eta must be in [0, 1]")
    if cfg.ptpt_urgency:
        if "ptpt_4bit" in cfg.methods:
            raise ValueError("ptpt_urgency is implemented for ptpt_topk only")
        if cfg.ptpt_calr:
            raise ValueError("ptpt_urgency is not compatible with ptpt_calr")
    if cfg.ptpt_pzdr:
        if "ptpt_4bit" in cfg.methods:
            raise ValueError("ptpt_pzdr is implemented for ptpt_topk only")
        if cfg.ptpt_calr:
            raise ValueError("ptpt_pzdr is not compatible with ptpt_calr")
        if int(cfg.ptpt_fs_rank) != 0:
            raise ValueError("ptpt_pzdr is not compatible with ptpt_fs_rank > 0")
        if int(cfg.ptpt_final_planes) != 1:
            raise ValueError("ptpt_pzdr requires ptpt_final_planes == 1")
    if not (0 <= int(cfg.ptpt_ortho_steps) <= 10):
        raise ValueError("ptpt_ortho_steps must be in [0, 10]")
    if not (0.0 < float(cfg.ptpt_ortho_stop_frac) <= 1.0):
        raise ValueError("ptpt_ortho_stop_frac must be in (0, 1]")
    if not (0.0 < float(cfg.ptpt_ortho_blend) <= 1.0):
        raise ValueError("ptpt_ortho_blend must be in (0, 1]")
    if not (0.0 <= float(cfg.ptpt_ortho_eff_rank_thresh) <= 1.0):
        raise ValueError("ptpt_ortho_eff_rank_thresh must be in [0, 1]")
    if int(cfg.ptpt_ortho_gate_every) < 1:
        raise ValueError("ptpt_ortho_gate_every must be >= 1")
    if int(cfg.ptpt_ortho_steps) > 0 and "ptpt_4bit" in cfg.methods:
        raise ValueError("ptpt_ortho_steps is implemented for ptpt_topk only")
    if not (0.0 < float(cfg.ptpt_flip_thermostat_gain) <= 2.0):
        raise ValueError("ptpt_flip_thermostat_gain must be in (0, 2]")
    if int(cfg.ptpt_flip_thermostat_window) < 1:
        raise ValueError("ptpt_flip_thermostat_window must be >= 1")
    if not (1.0 <= float(cfg.ptpt_flip_thermostat_init) <= 127.0):
        raise ValueError("ptpt_flip_thermostat_init must be in [1, 127]")
    if not (0.0 < float(cfg.ptpt_flip_target_scale) <= 100.0):
        raise ValueError("ptpt_flip_target_scale must be in (0, 100]")
    if int(cfg.ptpt_flip_thermostat_warmup) < 0:
        raise ValueError("ptpt_flip_thermostat_warmup must be >= 0")
    if cfg.ptpt_flip_thermostat and cfg.lr_disc <= 0:
        raise ValueError("ptpt_flip_thermostat requires lr_disc > 0")
    if cfg.ptpt_k1_thresh_schedule not in ("linear", "cosine", "inv_lr"):
        raise ValueError("ptpt_k1_thresh_schedule must be linear, cosine, or inv_lr")
    if (
        cfg.ptpt_k1_thresh_schedule == "inv_lr"
        and cfg.ptpt_k1_thresh_start
        and cfg.ptpt_k1_thresh_end
        and cfg.ptpt_k1_thresh_end < cfg.ptpt_k1_thresh_start
    ):
        raise ValueError("inv_lr threshold schedule requires end >= start")
    if not (0.0 <= cfg.ptpt_stagger_frac <= 0.5):
        raise ValueError("ptpt_stagger_frac must be in [0, 0.5]")
    if cfg.ptpt_n_bisect < 1:
        raise ValueError("ptpt_n_bisect must be >= 1")
    if cfg.num_planes not in (1, 2, 3):
        raise ValueError("num_planes must be 1, 2, or 3")
    if cfg.tbp_bits not in (4, 5, 6):
        raise ValueError("tbp_bits must be 4, 5, or 6")
    max_t = 1 << (cfg.tbp_bits - 1)
    if cfg.tbp_threshold is not None and not (1 <= cfg.tbp_threshold <= max_t):
        raise ValueError(f"tbp_threshold must be in [1, {max_t}] for tbp_bits={cfg.tbp_bits}")
    if not (0.0 <= cfg.tbp_k <= 1.0):
        raise ValueError("tbp_k must be in [0, 1]")
    if cfg.tbp_k_end is not None and not (0.0 <= cfg.tbp_k_end <= 1.0):
        raise ValueError("tbp_k_end must be in [0, 1]")
    if cfg.lr_adam < 0 or cfg.lr_disc < 0:
        raise ValueError("learning rates must be non-negative")
    if cfg.device not in ("cuda", "cpu", "auto"):
        raise ValueError("device must be cuda, cpu, or auto")
    if cfg.data_sampling not in ("random", "stream"):
        raise ValueError("data_sampling must be 'random' or 'stream'")
    return cfg


def load_config_dict(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Config JSON must be an object")
    valid = {f.name for f in fields(ExperimentConfig)}
    unknown = set(data) - valid
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    return data


def config_from_sources(config_path: str | None, cli_overrides: dict) -> ExperimentConfig:
    values = asdict(ExperimentConfig())  # defaults (fields with default_factory evaluated)
    if config_path:
        values.update(load_config_dict(config_path))
    for k, v in cli_overrides.items():
        if v is not None:
            values[k] = v
    cfg = ExperimentConfig(**values)
    return validate_config(cfg)


def run_config_dict(cfg: ExperimentConfig, method: str, dataset: str, seed: int) -> dict:
    d = asdict(cfg)
    for k in _EXPERIMENT_ONLY_FIELDS:
        d.pop(k, None)
    d["method"] = method
    d["dataset"] = dataset
    d["seed"] = int(seed)
    return d
