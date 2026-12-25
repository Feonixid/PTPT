"""Training loop and diagnostics for one (method, dataset, seed) run."""

from __future__ import annotations

import math
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .annealing import AdaptiveAnnealer, annealing_schedule
from .data import NonRepeatingStream, evaluate, get_batch
from .layers import PTPT4BitLinear, PTPTTopKLinear
from .models import ALL_METHODS, MiniBitGPT, count_parameters
from .tbp import TBPLinear
from .config import ExperimentConfig, run_config_dict

PTPT_LAYER_TYPES = (PTPTTopKLinear, PTPT4BitLinear)


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed % (2**32))
    except Exception:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False


def _tensor_bytes_zero_dedup(module: nn.Module, include_buffers: bool = True) -> tuple[int, int]:
    seen: set[int] = set()
    total = 0
    trainable = 0
    for p in module.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        total += p.numel() * p.element_size()
        if p.requires_grad:
            trainable += p.numel()
    if include_buffers:
        for b in module.buffers():
            if id(b) in seen:
                continue
            seen.add(id(b))
            total += b.numel() * b.element_size()
    return total, trainable


def _peak_vram_mb(device: torch.device) -> tuple[float, float]:
    if device.type != "cuda":
        return 0.0, 0.0
    alloc = torch.cuda.max_memory_allocated(device) / (1024**2)
    reserved = torch.cuda.max_memory_reserved(device) / (1024**2)
    return round(float(alloc), 2), round(float(reserved), 2)


def discrete_diagnostics(model: nn.Module) -> dict:
    total = 0
    zeros = 0
    layers = []
    first_ptpt_planes = None
    bits_weighted = 0.0
    aux_bits_weighted = 0.0
    bits_numel = 0
    planes_histogram: dict[str, int] = {}
    protected_layers: list[str] = []
    ptpt_flip_count = 0
    ptpt_weight_steps = 0
    calr_active_layers = 0
    calr_res_abs_sum = 0.0
    calr_res_numel = 0
    pzdr_armed_count = 0
    pzdr_rev_sum = 0
    pzdr_disarm_sum = 0
    for idx, (name, m) in enumerate(model.named_modules()):
        if isinstance(m, TBPLinear):
            w = m.ternary_weight()
            z = int((w == 0).sum().item())
            n = int(w.numel())
            total += n
            zeros += z
            bits_weighted += n * math.log2(3.0)
            bits_numel += n
            layers.append(
                {
                    "name": name,
                    "type": "TBPLinear",
                    "out_features": m.out_features,
                    "in_features": m.in_features,
                    "persistent_state_bytes": m.persistent_state_bytes(),
                    "counter_bits": m.counter_bits,
                    "threshold": m.threshold,
                    "k_frac": round(float(m.k_frac), 8),
                    "updates": int(m._update_count),
                    "zero_fraction": round(z / max(1, n), 6),
                }
            )
        elif isinstance(m, PTPT_LAYER_TYPES):
            if first_ptpt_planes is None:
                first_ptpt_planes = int(m.active_planes)
            pzdr_enabled = bool(getattr(m, "pzdr", False))
            armed_here = (
                int((m.z_int.abs() == 2).sum().item())
                if pzdr_enabled and int(m.active_planes) == 1
                else 0
            )
            if pzdr_enabled:
                z = int(((m.z_int == 0) | (m.z_int.abs() == 2)).sum().item())
                pzdr_armed_count += armed_here
            else:
                z = int((m.z_int == 0).sum().item())
            n = int(m.z_int.numel())
            total += n
            zeros += z
            k_planes = int(m.active_planes)
            bits_weighted += n * k_planes * math.log2(3.0)
            fs_rank = int(getattr(m, "fs_rank", 0))
            if fs_rank > 0:
                # fp32 side factors U (out x R) and V (in x R) amortized over
                # the n ternary weights of this layer.
                aux_bits_weighted += 32.0 * fs_rank * (m.in_features + m.out_features)
            bits_numel += n
            planes_histogram[str(k_planes)] = planes_histogram.get(str(k_planes), 0) + 1
            if bool(getattr(m, "protect_planes", False)):
                protected_layers.append(name)
            fs_rank = int(getattr(m, "fs_rank", 0))
            fs_info: dict = {}
            if fs_rank > 0:
                with torch.no_grad():
                    s_val = m._fs_scale()
                fs_info = {
                    "fs_scale_mean": round(float(s_val.mean().item()), 6),
                    "fs_scale_std": round(float(s_val.std().item()), 6),
                    "fs_scale_min": round(float(s_val.min().item()), 6),
                    "fs_scale_max": round(float(s_val.max().item()), 6),
                }
            flips = int(m._flip_total.item()) if hasattr(m, "_flip_total") else 0
            updates = int(getattr(m, "_update_steps", 0))
            ptpt_flip_count += flips
            ptpt_weight_steps += updates * n
            calr_enabled = bool(getattr(m, "calr", False))
            curv_thresh = bool(getattr(m, "curv_thresh", False))
            curv_info: dict = {
                "curv_thresh": curv_thresh,
                "curv_alpha": float(getattr(m, "curv_alpha", 0.5)),
            }
            if curv_thresh and hasattr(m, "_curv_scale_vec"):
                s_vec = m._curv_scale_vec()
                if s_vec is not None and s_vec.numel():
                    curv_info["curv_scale_min"] = round(float(s_vec.min().item()), 6)
                    curv_info["curv_scale_max"] = round(float(s_vec.max().item()), 6)
            urgency_enabled = bool(getattr(m, "urgency", False))
            urgency_info: dict = {
                "urgency": urgency_enabled,
                "urgency_eta": float(getattr(m, "urgency_eta", 0.5)),
            }
            pzdr_rev = int(getattr(m, "_pzdr_rev_total", 0))
            pzdr_disarm = int(getattr(m, "_pzdr_disarm_total", 0))
            if pzdr_enabled:
                pzdr_rev_sum += pzdr_rev
                pzdr_disarm_sum += pzdr_disarm
            pzdr_info: dict = {
                "pzdr": pzdr_enabled,
                "pzdr_direct_reversals": pzdr_rev,
                "pzdr_disarms": pzdr_disarm,
                "armed_zero_fraction": round(armed_here / max(1, n), 6),
            }
            calr_info: dict = {"calr_active": False}
            if calr_enabled and k_planes == 1:
                with torch.no_grad():
                    q_calr = m._calr_unit_weight(dtype=torch.float32)
                    residual = (q_calr - m.z_int.to(torch.float32)).abs()
                res_abs_sum = float(residual.sum().item())
                calr_info = {
                    "calr_active": True,
                    "calr_residual_abs_mean": round(res_abs_sum / max(1, n), 8),
                    "calr_residual_abs_max": round(float(residual.max().item()), 8),
                }
                calr_active_layers += 1
                calr_res_abs_sum += res_abs_sum
                calr_res_numel += n
            layers.append(
                {
                    "name": name,
                    "type": type(m).__name__,
                    "out_features": m.out_features,
                    "in_features": m.in_features,
                    "persistent_state_bytes": m.persistent_state_bytes(),
                    "active_planes": k_planes,
                    "beta1": round(float(m.beta1), 6),
                    "beta2": round(float(m.beta2), 6),
                    "protected": bool(getattr(m, "protect_planes", False)),
                    "fs_rank": fs_rank,
                    "sensitivity_ema": round(float(getattr(m, "_sens_ema", torch.tensor(0.0)).item()), 8),
                    "zero_fraction": round(z / max(1, n), 6),
                    "updates": updates,
                    "flips": flips,
                    "flips_per_step": round(flips / updates, 8) if updates else 0.0,
                    "k1_threshold": (
                        round(float(m.k1_threshold), 6)
                        if m.k1_threshold is not None
                        else None
                    ),
                    "movable_only": bool(getattr(m, "movable_only", False)),
                    "thresh_enter_scale": float(getattr(m, "thresh_enter_scale", 1.0)),
                    "thresh_exit_scale": float(getattr(m, "thresh_exit_scale", 1.0)),
                    **curv_info,
                    **urgency_info,
                    **pzdr_info,
                    "ptpt_calr": calr_enabled,
                    **calr_info,
                    **fs_info,
                }
            )
    ptpt_layer_stats = [
        x for x in layers if x.get("type") in ("PTPTTopKLinear", "PTPT4BitLinear")
    ]
    updates_sum = sum(int(x.get("updates", 0)) for x in ptpt_layer_stats)
    flips_sum = sum(int(x.get("flips", 0)) for x in ptpt_layer_stats)
    k1_vals = [
        float(x["k1_threshold"])
        for x in ptpt_layer_stats
        if x.get("k1_threshold") is not None
    ]
    return {
        "discrete_layers": len(layers),
        "active_planes": first_ptpt_planes,
        "min_active_planes": min(int(x["active_planes"]) for x in layers if "active_planes" in x)
        if any("active_planes" in x for x in layers)
        else None,
        "max_active_planes": max(int(x["active_planes"]) for x in layers if "active_planes" in x)
        if any("active_planes" in x for x in layers)
        else None,
        "planes_histogram": planes_histogram if planes_histogram else None,
        "protected_layers": protected_layers,
        "effective_weight_bits_per_param": round(bits_weighted / bits_numel, 6)
        if bits_numel
        else None,
        "aux_scale_bits_per_param": round(aux_bits_weighted / bits_numel, 6)
        if bits_numel
        else 0.0,
        "total_code_bits_per_param": round(
            (bits_weighted + aux_bits_weighted) / bits_numel, 6
        )
        if bits_numel
        else None,
        "discrete_zero_weight_fraction": round(zeros / total, 6) if total else None,
        "flips_per_step_mean": (
            round(flips_sum / updates_sum, 8) if updates_sum else None
        ),
        "flips_per_weight_step_mean": (
            round(ptpt_flip_count / ptpt_weight_steps, 8)
            if ptpt_weight_steps
            else None
        ),
        "k1_threshold_mean": (
            round(sum(k1_vals) / len(k1_vals), 6) if k1_vals else None
        ),
        "pzdr_armed_zero_fraction": round(pzdr_armed_count / total, 6)
        if total
        else None,
        "pzdr_direct_reversals_total": pzdr_rev_sum,
        "pzdr_disarm_total": pzdr_disarm_sum,
        "pzdr_direct_reversals_per_weight_step": (
            round(pzdr_rev_sum / ptpt_weight_steps, 8) if ptpt_weight_steps else None
        ),
        "ptpt_calr": bool(
            any(bool(x.get("ptpt_calr", False)) for x in layers)
        ),
        "calr_active_layers": calr_active_layers,
        "calr_residual_abs_mean": (
            round(calr_res_abs_sum / calr_res_numel, 8)
            if calr_res_numel
            else None
        ),
        "layers": layers,
    }


def _ppl(loss: float) -> float | None:
    if not math.isfinite(loss):
        return None
    return math.exp(min(20.0, float(loss)))


def _k1_threshold_at(
    progress: float,
    start: float | None,
    end: float | None,
    schedule: str = "linear",
) -> float | None:
    """Interpolate the optional K=1 vote threshold at training progress p.

    ``inv_lr`` makes the threshold rise inversely to the AdamW cosine
    multiplier so the discrete flip rate decays together with the continuous
    learning rate (the first 5% warmup is not modelled explicitly).
    """
    if start is None and end is None:
        return None
    p = min(1.0, max(0.0, float(progress)))
    s = float(start if start is not None else end)
    e = float(end if end is not None else start)
    if schedule == "cosine":
        w = 0.5 * (1.0 + math.cos(math.pi * p))
        return e + (s - e) * w
    if schedule == "inv_lr" and s > 0.0 and e > 0.0:
        ratio = min(1.0, s / e)
        denom = ratio + (1.0 - ratio) * 0.5 * (1.0 + math.cos(math.pi * p))
        return s / denom
    return s + (e - s) * p


def _stagger_block_index(layer_name: str) -> int:
    """Extract the transformer block index from ``blocks.<i>....`` names."""
    parts = layer_name.split(".")
    if len(parts) >= 2 and parts[0] == "blocks":
        try:
            return int(parts[1])
        except ValueError:
            return 0
    return 0


def run_single(
    cfg: ExperimentConfig,
    *,
    method: str,
    dataset: str,
    seed: int,
    train_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    vocab_size: int,
    device: torch.device,
    verbose: bool = True,
) -> tuple[dict, dict]:
    """Run one method/dataset/seed.  Returns (run_config, result)."""
    if method not in ALL_METHODS:
        raise ValueError(f"Unknown method: {method}")
    set_seed(int(seed))
    torch.set_float32_matmul_precision("high")

    use_bf16 = bool(cfg.bf16 and device.type == "cuda")

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    effective_in_backward = bool(cfg.ptpt_in_backward) and int(cfg.grad_accum) == 1
    layer_kwargs = dict(
        top_k_frac=float(cfg.ptpt_top_k_frac),
        n_bisect=int(cfg.ptpt_n_bisect),
        use_triton=bool(cfg.use_triton),
        # With accumulation, sum G over all microbatches and apply exactly one
        # discrete update per optimizer step (in-backward otherwise).
        update_in_backward=effective_in_backward,
        num_planes=int(cfg.num_planes),
        tbp_bits=int(cfg.tbp_bits),
        tbp_threshold=cfg.tbp_threshold,
        tbp_k_frac=float(cfg.tbp_k),
        use_col_scale=bool(cfg.ptpt_col_scale),
        calr=bool(cfg.ptpt_calr),
        calr_gate=float(cfg.ptpt_calr_gate),
        fs_rank=int(cfg.ptpt_fs_rank),
        movable_only=bool(cfg.ptpt_movable_only),
        thresh_enter_scale=float(cfg.ptpt_thresh_enter_scale),
        thresh_exit_scale=float(cfg.ptpt_thresh_exit_scale),
        curv_thresh=bool(cfg.ptpt_curv_thresh),
        curv_alpha=float(cfg.ptpt_curv_alpha),
        urgency=bool(cfg.ptpt_urgency),
        urgency_eta=float(cfg.ptpt_urgency_eta),
        pzdr=bool(cfg.ptpt_pzdr),
        ortho_steps=int(cfg.ptpt_ortho_steps),
        ortho_blend=float(cfg.ptpt_ortho_blend),
        ortho_eff_rank_thresh=float(cfg.ptpt_ortho_eff_rank_thresh),
        ortho_pre_vcol=bool(cfg.ptpt_ortho_pre_vcol),
        ortho_gate_every=int(cfg.ptpt_ortho_gate_every),
    )
    model = MiniBitGPT(
        vocab_size,
        method,
        dim=int(cfg.dim),
        depth=int(cfg.depth),
        n_heads=int(cfg.heads),
        max_seq_len=int(cfg.seq_len),
        **layer_kwargs,
    )
    model = model.to(device)

    param_counts = count_parameters(model)
    model_tensor_bytes, trainable_numel = _tensor_bytes_zero_dedup(model)
    optimizer_state_bytes_est = 8 * trainable_numel  # AdamW exp_avg + exp_avg_sq (fp32)

    ptpt_layers = [m for m in model.modules() if isinstance(m, PTPT_LAYER_TYPES)]
    ptpt_named = [
        (name, m) for name, m in model.named_modules() if isinstance(m, PTPT_LAYER_TYPES)
    ]
    tbp_layers = [m for m in model.modules() if isinstance(m, TBPLinear)]
    protect_frac = float(cfg.ptpt_protect_frac)
    k_frac_end = cfg.ptpt_top_k_frac_end
    final_planes = int(cfg.ptpt_final_planes)
    if cfg.data_sampling == "stream":
        stream = NonRepeatingStream(
            train_tokens,
            int(cfg.batch_size),
            int(cfg.seq_len),
            seed=int(seed),
        )
    else:
        stream = None
    if protect_frac > 0.0:
        for layer in ptpt_layers:
            layer.track_sensitivity = True
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    # PTPT-FS side factors U,V are tiny scale parameters with their own LR
    # multiplier; all other trainable parameters use the standard AdamW LR.
    fs_param_ids = {
        id(par)
        for module in model.modules()
        if int(getattr(module, "fs_rank", 0)) > 0
        for par in (module.fs_u, module.fs_v)
    }
    base_params = [p for p in trainable_params if id(p) not in fs_param_ids]
    fs_params = [p for p in trainable_params if id(p) in fs_param_ids]
    opt_groups = []
    if base_params:
        opt_groups.append({"params": base_params, "lr_scale": 1.0})
    if fs_params:
        opt_groups.append(
            {"params": fs_params, "lr_scale": float(cfg.ptpt_fs_lr_scale)}
        )
    if not opt_groups:
        opt_groups = [{"params": [], "lr_scale": 1.0}]
    optimizer = torch.optim.AdamW(
        opt_groups,
        lr=float(cfg.lr_adam),
        weight_decay=0.1,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )
    annealer = (
        AdaptiveAnnealer(cfg.steps)
        if (method in ("ptpt_topk", "ptpt_4bit") and cfg.schedule == "adaptive")
        else None
    )

    history: list[dict] = []
    best_val = float("inf")
    best_step = 0
    t0 = time.time()
    last_train_loss = float("nan")
    last_loss_for_annealer = 10.0
    vram_alloc_sum = 0.0
    vram_reserved_sum = 0.0
    vram_samples = 0
    protect_decided = False
    protected_layer_names: list[str] = []
    stop_step = int(cfg.stop_step) if cfg.stop_step is not None else int(cfg.steps)
    stop_step = max(1, min(int(cfg.steps), stop_step))
    use_thermostat = bool(cfg.ptpt_flip_thermostat)
    thermo_window = int(cfg.ptpt_flip_thermostat_window)
    thermo_gain = float(cfg.ptpt_flip_thermostat_gain)
    thermo_target_scale = float(cfg.ptpt_flip_target_scale)
    thermo_warmup = int(cfg.ptpt_flip_thermostat_warmup)
    if use_thermostat:
        init_t = float(cfg.ptpt_flip_thermostat_init)
        for layer in ptpt_layers:
            layer.k1_threshold = init_t

    for step in range(1, stop_step + 1):
        model.train()
        progress = (step - 1) / max(1, int(cfg.steps) - 1)
        warmup = min(1.0, step / max(1, int(0.05 * cfg.steps)))
        cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        lr_mult = warmup * max(0.1, cos)
        for pg in optimizer.param_groups:
            pg["lr"] = float(cfg.lr_adam) * lr_mult * float(pg.get("lr_scale", 1.0))

        if ptpt_layers:
            if annealer is not None:
                b1, b2 = annealer.step(step, last_loss_for_annealer)
                layer_schedules = [(b1, b2)] * len(ptpt_named)
            else:
                b1, b2 = annealing_schedule(progress, schedule=cfg.schedule)
                stagger = float(cfg.ptpt_stagger_frac)
                if stagger > 0.0:
                    layer_schedules = []
                    for name, _ in ptpt_named:
                        block_idx = _stagger_block_index(name)
                        if int(cfg.depth) > 1:
                            offset = (
                                (block_idx / max(1, int(cfg.depth) - 1)) - 0.5
                            ) * stagger
                        else:
                            offset = 0.0
                        p_loc = min(1.0, max(0.0, progress + offset))
                        layer_schedules.append(
                            annealing_schedule(p_loc, schedule=cfg.schedule)
                        )
                    b1 = min(item[0] for item in layer_schedules)
                    b2 = min(item[1] for item in layer_schedules)
                else:
                    layer_schedules = [(b1, b2)] * len(ptpt_named)
            # Optional LR-coupled vote-rate annealing (Elastic PTPT): cosine
            # decay of the top-k fraction, entering the late rare-move phase.
            if k_frac_end is not None:
                cos_k = 0.5 * (1.0 + math.cos(math.pi * progress))
                k_now = float(k_frac_end) + (
                    float(cfg.ptpt_top_k_frac) - float(k_frac_end)
                ) * cos_k
                for layer in ptpt_layers:
                    layer.top_k_frac = float(k_now)
            # Sensitivity-guided heterogeneous plane allocation (Elastic PTPT):
            # at the start of the K=2->1 decay, protect the top-sensitivity
            # layers from losing their second trit plane.  Their beta1 stays at
            # 1 for the rest of training; all other layers collapse normally.
            if (
                protect_frac > 0.0
                and not protect_decided
                and b1 < 1.0 - 1e-9
            ):
                n_protect = max(1, int(round(protect_frac * len(ptpt_named))))
                ranking = sorted(
                    range(len(ptpt_named)),
                    key=lambda i: (
                        -float(getattr(ptpt_named[i][1], "_sens_ema", torch.tensor(0.0)).item()),
                        i,
                    ),
                )
                for i in ranking[:n_protect]:
                    ptpt_named[i][1].protect_planes = True
                protected_layer_names = [ptpt_named[i][0] for i in ranking[:n_protect]]
                protect_decided = True
            for i, (_, layer) in enumerate(ptpt_named):
                lb1, lb2 = layer_schedules[i]
                if final_planes >= 3:
                    lb2 = 1.0
                if final_planes >= 2 or bool(getattr(layer, "protect_planes", False)):
                    lb1 = 1.0
                layer.set_annealing(lb1, lb2)
            # Optional K=1 vote-threshold annealing (linear in progress).  This
            # is a discrete learning-rate schedule for the final plane: small T
            # early (larger effective steps), larger T late (stable fine-tune).
            t_now = _k1_threshold_at(
                progress,
                cfg.ptpt_k1_thresh_start,
                cfg.ptpt_k1_thresh_end,
                cfg.ptpt_k1_thresh_schedule,
            )
            if t_now is not None and not use_thermostat:
                for layer in ptpt_layers:
                    layer.k1_threshold = t_now
            # PTPT-Ortho annealing: run Newton-Schulz only in the high-SNR early
            # phase (progress < ortho_stop_frac), then hand off to raw G.
            if int(cfg.ptpt_ortho_steps) > 0:
                active_ortho = (
                    int(cfg.ptpt_ortho_steps)
                    if progress < float(cfg.ptpt_ortho_stop_frac)
                    else 0
                )
                for layer in ptpt_layers:
                    layer.ortho_steps = active_ortho
            # In-backward layers consume this lr during backward; deferred layers
            # consume it in finish_step() after the optimizer update.
            for layer in ptpt_layers:
                layer.begin_step(lr=float(cfg.lr_disc) * lr_mult)

        if tbp_layers:
            if cfg.tbp_k_end is None:
                k_now = float(cfg.tbp_k)
            else:
                k_now = float(cfg.tbp_k_end) + (
                    float(cfg.tbp_k) - float(cfg.tbp_k_end)
                ) * 0.5 * (1.0 + math.cos(math.pi * progress))
            for layer in tbp_layers:
                layer.k_frac = float(k_now)

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(int(cfg.grad_accum)):
            if stream is not None:
                x, y = stream.next_batch()
            else:
                x, y = get_batch(train_tokens, int(cfg.batch_size), int(cfg.seq_len))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(x)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), y.reshape(-1)
                )
            (loss / int(cfg.grad_accum)).backward()
            accum_loss += float(loss.item())
        last_train_loss = accum_loss / int(cfg.grad_accum)

        if trainable_params:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        for layer in ptpt_layers:
            if not layer.update_in_backward:
                layer.finish_step()
        for layer in tbp_layers:
            if not layer.update_in_backward:
                layer.finish_step()

        # Closed-loop per-layer K=1 flip-rate thermostat.  The target flip rate
        # is tied to the AdamW cosine multiplier (floor 0.1) and the threshold
        # multiplier is updated in log space from the observed flips/window.
        if use_thermostat and step % thermo_window == 0:
            if step <= thermo_warmup:
                # Vote counters start empty; do not let their transient low
                # flip rate drive the early threshold down.  Discard the
                # window so the first active comparison spans only one window.
                for layer in ptpt_layers:
                    layer.consume_flip_window()
            else:
                cos_now = 0.5 * (1.0 + math.cos(math.pi * progress))
                target_rate = (
                    float(cfg.lr_disc) * max(0.1, cos_now) * thermo_target_scale
                )
                for layer in ptpt_layers:
                    flips_window = layer.consume_flip_window()
                    if layer.active_planes != 1:
                        continue
                    denom = max(1, int(layer.z_int.numel()) * thermo_window)
                    rate = flips_window / denom
                    old_t = (
                        float(layer.k1_threshold)
                        if layer.k1_threshold is not None
                        else 12.0
                    )
                    ratio = max(0.25, min(4.0, rate / max(target_rate, 1e-12)))
                    new_t = old_t * (ratio ** thermo_gain)
                    layer.k1_threshold = max(1.0, min(127.0, new_t))

        # Annealer sees the previous step's training loss (kept from old code).
        last_loss_for_annealer = last_train_loss

        # Steady-state VRAM sample after optimizer/discrete updates.  Peak
        # allocated VRAM (including transient activations) is reported
        # separately by the CUDA allocator statistics.
        if device.type == "cuda":
            vram_alloc_sum += torch.cuda.memory_allocated(device) / (1024**2)
            vram_reserved_sum += torch.cuda.memory_reserved(device) / (1024**2)
            vram_samples += 1

        if (
            step % int(cfg.eval_every) == 0
            or step == int(cfg.steps)
            or step == stop_step
        ):
            val_loss = evaluate(
                model,
                val_tokens,
                int(cfg.batch_size),
                int(cfg.seq_len),
                use_bf16=use_bf16,
                eval_batches=int(cfg.eval_batches),
            )
            if math.isfinite(val_loss) and val_loss < best_val:
                best_val = val_loss
                best_step = step
            diag = discrete_diagnostics(model)
            peak_alloc, peak_reserved = _peak_vram_mb(device)
            avg_alloc = round(vram_alloc_sum / vram_samples, 2) if vram_samples else 0.0
            avg_reserved = (
                round(vram_reserved_sum / vram_samples, 2) if vram_samples else 0.0
            )
            rec = {
                "step": step,
                "train_loss": round(last_train_loss, 6) if math.isfinite(last_train_loss) else None,
                "val_loss": round(val_loss, 6) if math.isfinite(val_loss) else None,
                "val_ppl": round(_ppl(val_loss), 4) if _ppl(val_loss) is not None else None,
                "active_planes": diag["active_planes"],
                "discrete_zero_weight_fraction": diag["discrete_zero_weight_fraction"],
                "flips_per_step_mean": diag["flips_per_step_mean"],
                "flips_per_weight_step_mean": diag["flips_per_weight_step_mean"],
                "k1_threshold_mean": diag["k1_threshold_mean"],
                "pzdr_armed_zero_fraction": diag.get("pzdr_armed_zero_fraction"),
                "pzdr_direct_reversals_total": diag.get("pzdr_direct_reversals_total"),
                "pzdr_disarm_total": diag.get("pzdr_disarm_total"),
                "pzdr_direct_reversals_per_weight_step": diag.get(
                    "pzdr_direct_reversals_per_weight_step"
                ),
                "peak_vram_mb": peak_alloc,
                "peak_vram_reserved_mb": peak_reserved,
                "avg_vram_mb": avg_alloc,
                "avg_vram_reserved_mb": avg_reserved,
                "elapsed_sec": round(time.time() - t0, 3),
            }
            history.append(rec)
            if verbose:
                vl = f"{val_loss:.4f}" if math.isfinite(val_loss) else "nan"
                ppl = _ppl(val_loss)
                ppls = f"{ppl:.2f}" if ppl is not None else "nan"
                print(
                    f"[{method}/{dataset}/seed{seed}] step={step:05d}/{cfg.steps} "
                    f"| train={last_train_loss:.4f} | val_loss={vl} (ppl={ppls}) "
                    f"| planes={rec['active_planes']} "
                    f"| zeros={rec['discrete_zero_weight_fraction']} "
                    f"| vram={peak_alloc:.0f}MB | t={time.time()-t0:.1f}s",
                    flush=True,
                )

    elapsed = time.time() - t0
    peak_alloc, peak_reserved = _peak_vram_mb(device)
    avg_alloc = round(vram_alloc_sum / vram_samples, 2) if vram_samples else 0.0
    avg_reserved = round(vram_reserved_sum / vram_samples, 2) if vram_samples else 0.0
    n_steps = max(1, stop_step)
    final_diag = discrete_diagnostics(model)
    final_diag["effective_update_in_backward"] = effective_in_backward
    final_diag["grad_accum"] = int(cfg.grad_accum)
    final_diag["data_sampling"] = cfg.data_sampling
    final_diag["steps_completed"] = int(stop_step)
    final_diag["planned_steps"] = int(cfg.steps)
    final_diag["stop_step"] = cfg.stop_step
    final_diag["tokens_seen"] = int(
        stop_step * int(cfg.batch_size) * int(cfg.grad_accum) * int(cfg.seq_len)
    )
    final_diag["protected_frac_requested"] = protect_frac
    final_diag["protected_layers"] = list(protected_layer_names)
    final_diag["ptpt_col_scale"] = bool(cfg.ptpt_col_scale)
    final_diag["ptpt_calr"] = bool(cfg.ptpt_calr)
    final_diag["ptpt_calr_gate"] = float(cfg.ptpt_calr_gate)
    final_diag["ptpt_calr_active_layers"] = int(final_diag.get("calr_active_layers", 0))
    final_diag["ptpt_calr_training_forward_changed"] = bool(
        final_diag["ptpt_calr_active_layers"] > 0
    )
    final_diag["ptpt_calr_inference_uses_z_only"] = True
    final_diag["ptpt_calr_extra_persistent_state_bits_per_param"] = 0.0
    final_diag["ptpt_calr_residual_abs_mean"] = final_diag.get("calr_residual_abs_mean")
    final_diag["ptpt_k1_thresh_start"] = cfg.ptpt_k1_thresh_start
    final_diag["ptpt_k1_thresh_end"] = cfg.ptpt_k1_thresh_end
    final_diag["ptpt_k1_thresh_schedule"] = cfg.ptpt_k1_thresh_schedule
    final_diag["ptpt_fs_rank"] = int(cfg.ptpt_fs_rank)
    final_diag["ptpt_fs_lr_scale"] = float(cfg.ptpt_fs_lr_scale)
    final_diag["ptpt_movable_only"] = bool(cfg.ptpt_movable_only)
    final_diag["ptpt_thresh_enter_scale"] = float(cfg.ptpt_thresh_enter_scale)
    final_diag["ptpt_thresh_exit_scale"] = float(cfg.ptpt_thresh_exit_scale)
    final_diag["ptpt_curv_thresh"] = bool(cfg.ptpt_curv_thresh)
    final_diag["ptpt_curv_alpha"] = float(cfg.ptpt_curv_alpha)
    final_diag["ptpt_urgency"] = bool(cfg.ptpt_urgency)
    final_diag["ptpt_urgency_eta"] = float(cfg.ptpt_urgency_eta)
    final_diag["ptpt_pzdr"] = bool(cfg.ptpt_pzdr)
    final_diag["pzdr_armed_zero_fraction"] = final_diag.get(
        "pzdr_armed_zero_fraction"
    )
    final_diag["pzdr_direct_reversals_total"] = int(
        final_diag.get("pzdr_direct_reversals_total", 0)
    )
    final_diag["pzdr_disarm_total"] = int(final_diag.get("pzdr_disarm_total", 0))
    final_diag["pzdr_direct_reversals_per_weight_step"] = final_diag.get(
        "pzdr_direct_reversals_per_weight_step"
    )
    final_diag["ptpt_flip_thermostat"] = bool(cfg.ptpt_flip_thermostat)
    final_diag["ptpt_flip_thermostat_gain"] = float(cfg.ptpt_flip_thermostat_gain)
    final_diag["ptpt_flip_thermostat_window"] = int(cfg.ptpt_flip_thermostat_window)
    final_diag["ptpt_flip_thermostat_init"] = float(cfg.ptpt_flip_thermostat_init)
    final_diag["ptpt_flip_target_scale"] = float(cfg.ptpt_flip_target_scale)
    final_diag["ptpt_flip_thermostat_warmup"] = int(
        cfg.ptpt_flip_thermostat_warmup
    )
    final_diag["ptpt_final_k1_thresholds"] = [
        round(float(m.k1_threshold), 6)
        for m in ptpt_layers
        if m.k1_threshold is not None
    ]
    ptpt_diag_layers = [
        x
        for x in final_diag["layers"]
        if x.get("type") in ("PTPTTopKLinear", "PTPT4BitLinear")
    ]
    total_updates = sum(int(x.get("updates", 0)) for x in ptpt_diag_layers)
    total_flips = sum(int(x.get("flips", 0)) for x in ptpt_diag_layers)
    final_diag["ptpt_flips_per_step_mean"] = (
        round(total_flips / total_updates, 8) if total_updates else None
    )

    # Per-layer summary uses the same normalized metric as the thermostat.
    total_weight_steps = sum(
        int(x.get("updates", 0)) * int(x["out_features"]) * int(x["in_features"])
        for x in ptpt_diag_layers
    )
    final_diag["ptpt_flips_per_weight_step_mean"] = (
        round(total_flips / total_weight_steps, 8) if total_weight_steps else None
    )
    final_diag["stream_epochs"] = int(stream.epoch) if stream is not None else None
    final_diag["stream_windows_seen"] = (
        int(stream.windows_seen) if stream is not None else None
    )
    discrete_state_bytes = int(
        sum(layer["persistent_state_bytes"] for layer in final_diag["layers"])
    )
    # Drop verbose per-layer list from the summary?  Keep final diagnostics as
    # a separate return field; result gets compact aggregates only.
    final_val = history[-1]["val_loss"] if history else None
    result = {
        "method": method,
        "dataset": dataset,
        "seed": int(seed),
        "grad_accum": int(cfg.grad_accum),
        "update_in_backward_effective": effective_in_backward,
        "total_params": param_counts["total"],
        "trainable_params": param_counts["trainable"],
        "best_val_loss": round(best_val, 6) if math.isfinite(best_val) else None,
        "best_val_ppl": round(_ppl(best_val), 4) if _ppl(best_val) is not None else None,
        "best_step": best_step if best_step else None,
        "final_train_loss": round(last_train_loss, 6)
        if math.isfinite(last_train_loss)
        else None,
        "final_val_loss": final_val,
        "final_val_ppl": history[-1]["val_ppl"] if history else None,
        "active_planes_final": final_diag["active_planes"],
        "min_active_planes_final": final_diag["min_active_planes"],
        "max_active_planes_final": final_diag["max_active_planes"],
        "planes_histogram_final": final_diag["planes_histogram"],
        "effective_weight_bits_per_param": final_diag[
            "effective_weight_bits_per_param"
        ],
        "aux_scale_bits_per_param": final_diag["aux_scale_bits_per_param"],
        "total_code_bits_per_param": final_diag["total_code_bits_per_param"],
        "ptpt_fs_rank": final_diag["ptpt_fs_rank"],
        "ptpt_fs_lr_scale": final_diag["ptpt_fs_lr_scale"],
        "protected_layers": final_diag["protected_layers"],
        "ptpt_col_scale": final_diag["ptpt_col_scale"],
        "ptpt_calr": final_diag["ptpt_calr"],
        "ptpt_calr_gate": final_diag["ptpt_calr_gate"],
        "ptpt_calr_active_layers": final_diag["ptpt_calr_active_layers"],
        "ptpt_calr_training_forward_changed": final_diag[
            "ptpt_calr_training_forward_changed"
        ],
        "ptpt_calr_inference_uses_z_only": final_diag[
            "ptpt_calr_inference_uses_z_only"
        ],
        "ptpt_calr_extra_persistent_state_bits_per_param": final_diag[
            "ptpt_calr_extra_persistent_state_bits_per_param"
        ],
        "ptpt_calr_residual_abs_mean": final_diag["ptpt_calr_residual_abs_mean"],
        "ptpt_k1_thresh_start": final_diag["ptpt_k1_thresh_start"],
        "ptpt_k1_thresh_end": final_diag["ptpt_k1_thresh_end"],
        "ptpt_k1_thresh_schedule": final_diag["ptpt_k1_thresh_schedule"],
        "ptpt_movable_only": final_diag["ptpt_movable_only"],
        "ptpt_thresh_enter_scale": final_diag["ptpt_thresh_enter_scale"],
        "ptpt_thresh_exit_scale": final_diag["ptpt_thresh_exit_scale"],
        "ptpt_curv_thresh": final_diag["ptpt_curv_thresh"],
        "ptpt_curv_alpha": final_diag["ptpt_curv_alpha"],
        "ptpt_urgency": final_diag["ptpt_urgency"],
        "ptpt_urgency_eta": final_diag["ptpt_urgency_eta"],
        "ptpt_pzdr": final_diag["ptpt_pzdr"],
        "ptpt_ortho_steps": int(cfg.ptpt_ortho_steps),
        "ptpt_ortho_stop_frac": float(cfg.ptpt_ortho_stop_frac),
        "ptpt_ortho_blend": float(cfg.ptpt_ortho_blend),
        "ptpt_ortho_eff_rank_thresh": float(cfg.ptpt_ortho_eff_rank_thresh),
        "ptpt_ortho_pre_vcol": bool(cfg.ptpt_ortho_pre_vcol),
        "ptpt_ortho_gate_every": int(cfg.ptpt_ortho_gate_every),
        "pzdr_armed_zero_fraction": final_diag["pzdr_armed_zero_fraction"],
        "pzdr_direct_reversals_total": final_diag["pzdr_direct_reversals_total"],
        "pzdr_disarm_total": final_diag["pzdr_disarm_total"],
        "pzdr_direct_reversals_per_weight_step": final_diag[
            "pzdr_direct_reversals_per_weight_step"
        ],
        "ptpt_flip_thermostat": final_diag["ptpt_flip_thermostat"],
        "ptpt_flip_thermostat_gain": final_diag["ptpt_flip_thermostat_gain"],
        "ptpt_flip_thermostat_window": final_diag["ptpt_flip_thermostat_window"],
        "ptpt_flip_thermostat_init": final_diag["ptpt_flip_thermostat_init"],
        "ptpt_flip_target_scale": final_diag["ptpt_flip_target_scale"],
        "ptpt_flip_thermostat_warmup": final_diag[
            "ptpt_flip_thermostat_warmup"
        ],
        "ptpt_final_k1_thresholds": final_diag["ptpt_final_k1_thresholds"],
        "ptpt_flips_per_step_mean": final_diag["ptpt_flips_per_step_mean"],
        "ptpt_flips_per_weight_step_mean": final_diag[
            "ptpt_flips_per_weight_step_mean"
        ],
        "discrete_zero_weight_fraction_final": final_diag["discrete_zero_weight_fraction"],
        "data_sampling": cfg.data_sampling,
        "steps_completed": final_diag["steps_completed"],
        "planned_steps": final_diag["planned_steps"],
        "stop_step": final_diag["stop_step"],
        "tokens_seen": final_diag["tokens_seen"],
        "stream_epochs": final_diag["stream_epochs"],
        "elapsed_sec": round(elapsed, 3),
        "ms_per_step": round(elapsed * 1000.0 / n_steps, 3),
        "steps_per_sec": round(n_steps / elapsed, 3) if elapsed > 0 else None,
        "avg_vram_mb": avg_alloc,
        "avg_vram_reserved_mb": avg_reserved,
        "peak_vram_mb": peak_alloc,
        "peak_vram_reserved_mb": peak_reserved,
        "model_tensor_bytes": int(model_tensor_bytes),
        "discrete_state_bytes": discrete_state_bytes,
        "optimizer_state_bytes_est": int(optimizer_state_bytes_est),
        "static_training_state_bytes_est": int(
            model_tensor_bytes + optimizer_state_bytes_est
        ),
        "history": history,
    }
    return result, final_diag
