"""Command-line interface: one general runner for all PTPT v2 methods."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback
from dataclasses import fields
from pathlib import Path

import torch

from .config import ExperimentConfig, config_from_sources, run_config_dict, validate_config
from .data import load_tokens
from .models import ALL_METHODS, METHOD_DESCRIPTIONS
from .provenance import RESULT_SCHEMA, collect_provenance
from .trainer import run_single


def _json_safe(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (int, str, bool)) or obj is None:
        return obj
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (Path, torch.device)):
        return str(obj)
    return obj


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    safe = _json_safe(payload)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(safe, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def run_key_for(run_cfg: dict) -> tuple[str, str]:
    canonical = json.dumps(run_cfg, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    key = (
        f"{run_cfg['method']}__{run_cfg['dataset']}__seed{run_cfg['seed']}"
        f"__{digest[:10]}"
    )
    return key, digest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Train/evaluate PTPT, faithful TBP, official BitNet b1.58 STE, or "
            "full-precision baselines with structured provenance."
        )
    )
    p.add_argument("--config", type=str, default=None, help="JSON config file")
    p.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument(
        "--datasets", "--dataset", dest="datasets", nargs="+", default=None,
        help="tinystories, wikitext2, or fineweb_edu (cached token files)",
    )
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--dim", type=int, default=None)
    p.add_argument("--depth", type=int, default=None)
    p.add_argument("--heads", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--lr-adam", type=float, default=None)
    p.add_argument("--lr-disc", type=float, default=None)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument(
        "--schedule", choices=["default", "early", "late", "adaptive"], default=None
    )
    p.add_argument(
        "--ptpt-stagger-frac",
        type=float,
        default=None,
        help=(
            "Per-block schedule stagger offset span (legacy PTPT used 0.12; "
            "0 keeps all layers on the same schedule)"
        ),
    )
    p.add_argument(
        "--stop-step",
        type=int,
        default=None,
        help=(
            "Stop after this many steps while keeping the full --steps "
            "schedule horizon (exact-prefix screening; default: run all steps)"
        ),
    )
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--eval-batches", type=int, default=None)
    p.add_argument("--ptpt-top-k-frac", type=float, default=None)
    p.add_argument(
        "--ptpt-top-k-frac-end",
        type=float,
        default=None,
        help="If set, cosine-decay the PTPT top-k vote fraction to this value",
    )
    p.add_argument(
        "--ptpt-protect-frac",
        type=float,
        default=None,
        help=(
            "Elastic PTPT: fraction of layers whose second trit plane is "
            "protected from K=2->1 collapse by sensitivity ranking (0 disables)"
        ),
    )
    p.add_argument(
        "--ptpt-final-planes",
        type=int,
        choices=[1, 2, 3],
        default=None,
        help="Final active trit-plane count (1 = standard 1.58-bit PTPT)",
    )
    p.add_argument(
        "--ptpt-col-scale",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Learn per-input-column scales W=gamma_row*Z*col_scale_col "
            "(master-free, negligible state; default off)"
        ),
    )
    p.add_argument(
        "--ptpt-calr",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "PTPT-CALR: at K=1 use q=clip(z+votes/round(T),-1,1) in the "
            "training forward/backward and scale gradients; inference still "
            "uses z only (default off preserves PTPT)"
        ),
    )
    p.add_argument(
        "--ptpt-calr-gate",
        type=float,
        default=None,
        help=(
            "CALR residual gate in [0,1): residual is zero until |votes|/T "
            "exceeds the gate, then ramps linearly to the flip boundary "
            "(default 0.0 = full CALR)"
        ),
    )
    p.add_argument(
        "--ptpt-k1-thresh-start",
        type=float,
        default=None,
        help="Optional K=1 vote threshold at training progress 0",
    )
    p.add_argument(
        "--ptpt-k1-thresh-end",
        type=float,
        default=None,
        help="Optional K=1 vote threshold at training progress 1 (linear)",
    )
    p.add_argument(
        "--ptpt-k1-thresh-schedule",
        choices=["linear", "cosine", "inv_lr"],
        default=None,
        help=(
            "Interpolation for the optional K=1 vote threshold: linear, cosine, "
            "or inv_lr (flip rate tracks the AdamW cosine LR multiplier)"
        ),
    )
    p.add_argument(
        "--ptpt-fs-rank",
        type=int,
        default=None,
        help=(
            "PTPT-FS rank for low-rank multiplicative side scales "
            "exp(clamp(U V^T)); 0 disables (default)"
        ),
    )
    p.add_argument(
        "--ptpt-fs-lr-scale",
        type=float,
        default=None,
        help="AdamW learning-rate multiplier for PTPT-FS U,V side factors (default 0.25)",
    )
    p.add_argument(
        "--ptpt-movable-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Restrict top-k voting to weights movable in the vote direction "
            "(TBP Algorithm 1 support rule; default off preserves v2.0 runs)"
        ),
    )
    p.add_argument(
        "--ptpt-thresh-enter-scale",
        type=float,
        default=None,
        help="K=1 threshold multiplier for 0 -> +/-1 transitions (default 1.0)",
    )
    p.add_argument(
        "--ptpt-thresh-exit-scale",
        type=float,
        default=None,
        help="K=1 threshold multiplier for +/-1 -> 0 transitions (default 1.0)",
    )
    p.add_argument(
        "--ptpt-curv-thresh",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Curvature-aware per-column vote thresholds (ptpt_topk): scale "
            "column j's threshold by activation-energy ratio**alpha"
        ),
    )
    p.add_argument(
        "--ptpt-curv-alpha",
        type=float,
        default=None,
        help=(
            "Exponent for curvature-aware per-column thresholds in [0,1] "
            "(default 0.5; 0 reproduces baseline PTPT)"
        ),
    )
    p.add_argument(
        "--ptpt-urgency",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Counter-alignment-weighted top-k selection (ptpt_topk): bonus "
            "for weights whose existing votes agree with the current vote direction"
        ),
    )
    p.add_argument(
        "--ptpt-urgency-eta",
        type=float,
        default=None,
        help=(
            "Strength of counter-alignment selection weighting in [0,1] "
            "(default 0.5; 0 reproduces baseline PTPT)"
        ),
    )
    p.add_argument(
        "--ptpt-pzdr",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Polarized-zero direct reversal at K=1 (ptpt_topk): erased +/-1 "
            "weights become training-only armed zeros (+/-2 codes decoding to 0) "
            "that commit a direct sign reversal on the next concordant vote"
        ),
    )
    p.add_argument(
        "--ptpt-ortho-steps",
        type=int,
        default=None,
        help=(
            "PTPT-Ortho: number of quintic Newton-Schulz orthogonalization "
            "iterations applied to the transient vote gradient (ptpt_topk only; "
            "0 disables; zero extra persistent state)"
        ),
    )
    p.add_argument(
        "--ptpt-ortho-stop-frac",
        type=float,
        default=None,
        help=(
            "Fraction of planned training steps during which PTPT-Ortho is active "
            "(1.0 = always on; e.g. 0.15 switches back to raw gradients at 15%% progress)"
        ),
    )
    p.add_argument(
        "--ptpt-ortho-blend",
        type=float,
        default=None,
        help=(
            "Mixing coefficient in (0, 1] for residual spectral voting: "
            "(1-alpha)*g_hat + alpha*o_hat (1.0 = pure ortho)"
        ),
    )
    p.add_argument(
        "--ptpt-ortho-eff-rank-thresh",
        type=float,
        default=None,
        help=(
            "Self-gating threshold on normalized effective rank r_eff/min(m,n) "
            "in [0, 1] (0 disables; smoothly fades ortho to raw g per layer)"
        ),
    )
    p.add_argument(
        "--ptpt-ortho-pre-vcol",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Update v_col on raw G and orthogonalize G*inv_c (eliminates v_col "
            "scale shock during ortho fade-out)"
        ),
    )
    p.add_argument(
        "--ptpt-ortho-gate-every",
        type=int,
        default=None,
        help=(
            "Recompute effective-rank gate every N steps (default 1; 16 removes "
            "most GPU->CPU sync overhead)"
        ),
    )
    p.add_argument(
        "--ptpt-flip-thermostat",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Closed-loop per-layer K=1 vote-threshold thermostat targeting a "
            "flip rate proportional to the cosine LR schedule"
        ),
    )
    p.add_argument(
        "--ptpt-flip-thermostat-gain",
        type=float,
        default=None,
        help="Log-threshold feedback gain for the flip-rate thermostat (default 0.5)",
    )
    p.add_argument(
        "--ptpt-flip-thermostat-window",
        type=int,
        default=None,
        help="Steps per flip-rate thermostat update window (default 100)",
    )
    p.add_argument(
        "--ptpt-flip-thermostat-init",
        type=float,
        default=None,
        help="Initial K=1 vote threshold used by the thermostat (default 12.0)",
    )
    p.add_argument(
        "--ptpt-flip-target-scale",
        type=float,
        default=None,
        help="Multiplier on the target flip rate lr_disc*max(0.1,cos) (default 1.0)",
    )
    p.add_argument(
        "--ptpt-flip-thermostat-warmup",
        type=int,
        default=None,
        help=(
            "Discard thermostat flip windows through this step (default 0); "
            "useful while vote counters fill and no steady flip rate exists"
        ),
    )
    p.add_argument("--ptpt-n-bisect", type=int, default=None)
    p.add_argument(
        "--ptpt-in-backward", action=argparse.BooleanOptionalAction, default=None
    )
    p.add_argument("--num-planes", type=int, choices=[1, 2, 3], default=None)
    p.add_argument("--tbp-bits", type=int, choices=[4, 5, 6], default=None)
    p.add_argument("--tbp-threshold", type=int, default=None)
    p.add_argument("--tbp-k", type=float, default=None, help="TBP vote fraction k")
    p.add_argument(
        "--tbp-k-end", type=float, default=None,
        help="If set, cosine-decay k from --tbp-k to this value",
    )
    p.add_argument(
        "--use-triton", action=argparse.BooleanOptionalAction, default=None,
        help="Use fused Triton kernels for PTPT/TBP activation+quant when on CUDA",
    )
    p.add_argument(
        "--data-sampling",
        choices=["random", "stream"],
        default=None,
        help=(
            "random: legacy with-replacement token windows; stream: shuffled "
            "non-overlapping windows (no token repeats before corpus end)"
        ),
    )
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--data-file", type=str, default=None)
    p.add_argument("--out", type=str, default=None, help="Results JSON path")
    p.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--list-methods", action="store_true")
    return p


def _load_state(out_path: Path) -> dict:
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            state = json.load(f)
        if not isinstance(state, dict) or "runs" not in state:
            raise ValueError(f"Existing results file has unexpected format: {out_path}")
        if state.get("schema_version") != RESULT_SCHEMA:
            raise ValueError(
                f"Results file schema {state.get('schema_version')!r} != {RESULT_SCHEMA!r}"
            )
        return state
    return {"schema_version": RESULT_SCHEMA, "runs": {}}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_methods:
        for name in ALL_METHODS:
            print(f"{name:16s} {METHOD_DESCRIPTIONS[name]}")
        return 0

    valid_fields = {f.name for f in fields(ExperimentConfig)}
    overrides = {
        k: v
        for k, v in vars(args).items()
        if k in valid_fields and v is not None
    }
    try:
        cfg = config_from_sources(args.config, overrides)
    except Exception as e:
        parser.error(str(e))
    if cfg.data_file is not None and len(cfg.datasets) > 1:
        parser.error("--data-file can only be used with a single dataset")
    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            parser.error("--device cuda requested but CUDA is not available")

    repo_root = Path(__file__).resolve().parents[1]
    out_path = Path(cfg.out)
    try:
        state = _load_state(out_path)
    except Exception as e:
        parser.error(str(e))

    collect_provenance(
        repo_root=repo_root, dataset_path=None, command=sys.argv
    )  # warm source hash; actual entry collects fresh timestamps
    cache_fingerprints: dict[str, str] = {}
    started = time.time()
    n_complete = n_skipped = n_errors = 0

    for dataset in cfg.datasets:
        try:
            data, data_path = load_tokens(
                dataset,
                data_dir=cfg.data_dir,
                data_file=cfg.data_file,
            )
        except Exception as e:
            print(f"[data error] {dataset}: {e}", file=sys.stderr)
            n_errors += 1
            continue
        train_tokens = data["train"].to(device)
        val_tokens = data["val"].to(device)
        vocab_size = int(data["vocab_size"])
        print(
            f"[data] {dataset}: {train_tokens.numel()/1e6:.2f}M train / "
            f"{val_tokens.numel()/1e6:.2f}M val tokens, vocab={vocab_size}, "
            f"file={data_path}",
            flush=True,
        )
        for method in cfg.methods:
            for seed in cfg.seeds:
                run_cfg = run_config_dict(cfg, method, dataset, int(seed))
                key, digest = run_key_for(run_cfg)
                existing = state["runs"].get(key)
                if (
                    existing is not None
                    and existing.get("status") == "complete"
                    and not cfg.overwrite
                ):
                    print(f"[skip] {key} already complete", flush=True)
                    n_skipped += 1
                    continue

                prov = collect_provenance(
                    repo_root=repo_root,
                    dataset_path=data_path,
                    command=sys.argv,
                    cache_fingerprints=cache_fingerprints,
                )
                prov["run_config_sha256"] = digest
                entry = {
                    "key": key,
                    "status": "running",
                    "started_utc": prov["timestamp_utc"],
                    "config": run_cfg,
                    "provenance": prov,
                    "result": None,
                    "diagnostics": None,
                }
                state["runs"][key] = entry
                atomic_write_json(out_path, state)
                try:
                    result, diag = run_single(
                        cfg,
                        method=method,
                        dataset=dataset,
                        seed=int(seed),
                        train_tokens=train_tokens,
                        val_tokens=val_tokens,
                        vocab_size=vocab_size,
                        device=device,
                        verbose=True,
                    )
                except Exception as e:
                    entry["status"] = "error"
                    entry["error"] = f"{type(e).__name__}: {e}"
                    entry["traceback"] = traceback.format_exc()
                    atomic_write_json(out_path, state)
                    n_errors += 1
                    print(f"[error] {key}: {e}", file=sys.stderr, flush=True)
                    traceback.print_exc()
                    continue
                entry["status"] = "complete"
                entry["result"] = result
                entry["diagnostics"] = diag
                entry["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                atomic_write_json(out_path, state)
                n_complete += 1
                print(
                    f"[done] {key}: best_ppl={result['best_val_ppl']} "
                    f"final_ppl={result['final_val_ppl']} "
                    f"time={result['elapsed_sec']}s "
                    f"avg_vram={result.get('avg_vram_mb')}MB "
                    f"peak_vram={result['peak_vram_mb']}MB "
                    f"-> {out_path}",
                    flush=True,
                )

    print(
        f"[summary] complete={n_complete} skipped={n_skipped} errors={n_errors} "
        f"elapsed={time.time()-started:.1f}s out={out_path}",
        flush=True,
    )
    return 1 if n_errors else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
