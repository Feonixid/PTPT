"""Structured provenance for reproducible runs."""

from __future__ import annotations

import hashlib
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from .data import sha256_file

PACKAGE_VERSION = "2.2.0"
RESULT_SCHEMA = "ptpt_v2.results/1"

# Version strings identify the implementation family.  Exact behavior is
# further pinned by source_sha256 plus every config flag in the run config
# (the v2.1/v2.2 opt-in flags default to unchanged legacy behavior).
ALGORITHM_VERSIONS = {
    "ptpt_topk": "PTPT-balanced-ternary-v2.2/int8-votes-fused-triton",
    "ptpt_4bit": "PTPT-balanced-ternary-v2.2/packed-nibble-votes-fused-triton",
    "tbp_votes": "TBP-Algorithm1-exact/packed-2bit-W+4/5/6bit-counters-in-backward",
    "bitnet_ste": "BitNet-b1.58-official-STE/per-tensor-absmean+per-token-absmax-int8",
    "bf16": "nn.Linear-full-precision-bf16-autocast",
    "fp32": "nn.Linear-full-precision",
}


def _try_triton_version() -> str | None:
    try:
        import triton  # type: ignore

        return getattr(triton, "__version__", "unknown")
    except Exception:
        return None


def _git_commit(repo_root: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def source_fingerprint(repo_root: Path) -> str:
    """Hash all package source files so results are tied to exact code."""
    h = hashlib.sha256()
    files: list[Path] = []
    pkg = repo_root / "ptpt"
    if pkg.is_dir():
        files.extend(sorted(p for p in pkg.rglob("*.py") if "__pycache__" not in p.parts))
    top_train = repo_root / "train.py"
    if top_train.is_file():
        files.append(top_train)
    for p in files:
        rel = p.relative_to(repo_root).as_posix().encode("utf-8")
        h.update(rel)
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def collect_provenance(
    *,
    repo_root: Path,
    dataset_path: Path | None = None,
    command: str | list[str] | None = None,
    cache_fingerprints: dict[str, str] | None = None,
) -> dict:
    """Collect environment, code, data, and command provenance."""
    if cache_fingerprints is None:
        cache_fingerprints = {}
    dataset_sha = None
    dataset_size = None
    if dataset_path is not None and Path(dataset_path).is_file():
        p = Path(dataset_path)
        dataset_size = p.stat().st_size
        key = str(p.resolve())
        if key not in cache_fingerprints:
            cache_fingerprints[key] = sha256_file(p)
        dataset_sha = cache_fingerprints[key]

    cuda_available = bool(torch.cuda.is_available())
    gpu_name = gpu_total_mb = gpu_capability = None
    if cuda_available:
        try:
            gpu_name = torch.cuda.get_device_name(torch.cuda.current_device())
            gpu_total_mb = round(
                torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
                / (1024**2),
                1,
            )
            gpu_capability = list(torch.cuda.get_device_capability(torch.cuda.current_device()))
        except Exception:
            pass
    cuda_version = torch.version.cuda
    if isinstance(command, (list, tuple)):
        command = " ".join(str(x) for x in command)

    return {
        "package": "ptpt_v2",
        "package_version": PACKAGE_VERSION,
        "result_schema": RESULT_SCHEMA,
        "algorithm_versions": dict(ALGORITHM_VERSIONS),
        "source_sha256": source_fingerprint(repo_root),
        "git_commit": _git_commit(repo_root),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "argv": list(sys.argv),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "torch": torch.__version__,
        "torch_cuda": cuda_version,
        "torch_cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "gpu_total_memory_mb": gpu_total_mb,
        "gpu_capability": gpu_capability,
        "triton": _try_triton_version(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "dataset": (
            {
                "path": str(Path(dataset_path).resolve()),
                "size_bytes": dataset_size,
                "sha256": dataset_sha,
            }
            if dataset_path is not None
            else None
        ),
    }
