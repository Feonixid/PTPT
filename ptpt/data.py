"""Dataset loading, token batching, and evaluation for the cached LM corpora."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import torch
import torch.nn.functional as F

# canonical dataset name -> candidate cache filenames (searched in data dirs)
DATASET_FILES: dict[str, tuple[str, ...]] = {
    "tinystories": ("tinystories_30M.pt", "tinystories_tokens.pt"),
    "wikitext2": ("wt2_tokens_256.pt", "wikitext2_tokens.pt"),
    "wikitext103": ("wikitext103_100M.pt",),
    "fineweb_edu": ("fineweb_edu_10bt_90M.pt",),
    "fineweb_edu_180m": ("fineweb_edu_10bt_180M.pt",),
    "fineweb_general": ("fineweb_general_100M.pt",),
}
DATASET_ALIASES = {
    "fineweb": "fineweb_edu",
    "fineweb-edu": "fineweb_edu",
    "fineweb_edu_10bt": "fineweb_edu",
    "fineweb10bt": "fineweb_edu",
    "wiki2": "wikitext2",
    "wt2": "wikitext2",
    "tiny_stories": "tinystories",
}


def canonical_dataset(name: str) -> str:
    key = name.strip().lower()
    key = DATASET_ALIASES.get(key, key)
    if key not in DATASET_FILES:
        raise ValueError(
            f"Unknown dataset {name!r}; choose from {sorted(DATASET_FILES)}"
        )
    return key


def candidate_data_files(dataset: str, data_dir: str | os.PathLike | None = None) -> list[Path]:
    dataset = canonical_dataset(dataset)
    dirs: list[Path] = []
    if data_dir is not None:
        dirs.append(Path(data_dir))
    env_dir = os.environ.get("PTPT_DATA_DIR")
    if env_dir:
        dirs.append(Path(env_dir))
    pkg_root = Path(__file__).resolve().parents[1]  # repository root (ptpt_v2)
    dirs.extend(
        [
            Path.cwd() / "data",
            pkg_root / "data",
            pkg_root.parent / "data",
        ]
    )
    out: list[Path] = []
    seen: set[str] = set()
    for d in dirs:
        for filename in DATASET_FILES[dataset]:
            p = d / filename
            key = str(p.resolve()) if p.exists() else str(p)
            if key not in seen:
                seen.add(key)
                out.append(p)
    return out


def resolve_data_file(
    dataset: str,
    data_dir: str | os.PathLike | None = None,
    data_file: str | os.PathLike | None = None,
) -> Path:
    if data_file is not None:
        p = Path(data_file)
        if not p.is_file():
            raise FileNotFoundError(f"Data file not found: {p}")
        return p
    candidates = candidate_data_files(dataset, data_dir)
    existing = [p for p in candidates if p.is_file()]
    if not existing:
        tried = "\n  ".join(str(p) for p in candidates[:6])
        raise FileNotFoundError(
            f"No cached token file for dataset {dataset!r}. Tried:\n  {tried}\n"
            "Pass --data-dir or --data-file, or set PTPT_DATA_DIR."
        )
    # Prefer the first existing candidate in search order.
    return existing[0]


def sha256_file(path: str | os.PathLike, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_tokens(
    dataset: str,
    data_dir: str | os.PathLike | None = None,
    data_file: str | os.PathLike | None = None,
    *,
    verify: bool = True,
) -> tuple[dict, Path]:
    """Load a cached token dict {'train','val','vocab_size'}."""
    dataset = canonical_dataset(dataset)
    path = resolve_data_file(dataset, data_dir, data_file)
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Older cached files may contain objects not whitelisted by weights_only.
        data = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict) or "train" not in data or "val" not in data:
        raise ValueError(f"Malformed token cache {path}")
    data = dict(data)
    data["train"] = torch.as_tensor(data["train"]).long()
    data["val"] = torch.as_tensor(data["val"]).long()
    vocab_size = data.get("vocab_size")
    if vocab_size is None:
        vocab_size = int(max(data["train"].max().item(), data["val"].max().item()) + 1)
    data["vocab_size"] = int(vocab_size)
    if verify:
        for split in ("train", "val"):
            t = data[split]
            if t.numel() == 0:
                raise ValueError(f"Empty {split} split in {path}")
            if int(t.min()) < 0 or int(t.max()) >= data["vocab_size"]:
                raise ValueError(
                    f"{split} token ids outside [0, {data['vocab_size']}) in {path}"
                )
    return data, path


def get_batch(tokens: torch.Tensor, batch_size: int, seq_len: int):
    """Sample contiguous next-token prediction batches from a 1-D token tensor."""
    n = tokens.size(0)
    if n <= seq_len + 1:
        raise ValueError("token split too short for the requested seq_len")
    ix = torch.randint(0, n - seq_len - 1, (batch_size,), device=tokens.device)
    offsets = torch.arange(seq_len, device=tokens.device).unsqueeze(0)
    x = tokens[ix.unsqueeze(1) + offsets]
    y = tokens[ix.unsqueeze(1) + offsets + 1]
    return x, y


class NonRepeatingStream:
    """Deterministic shuffled stream of non-overlapping next-token windows.

    Each window uses ``seq_len + 1`` consecutive tokens and window starts are
    spaced by ``seq_len + 1``, so no token is seen twice before the corpus is
    exhausted.  A new epoch starts (and is counted) only if a run requests more
    windows than the split contains.
    """

    def __init__(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        seq_len: int,
        seed: int = 0,
    ):
        if tokens.ndim != 1:
            raise ValueError("tokens must be a 1-D tensor")
        if batch_size < 1 or seq_len < 2:
            raise ValueError("batch_size must be >= 1 and seq_len >= 2")
        self.tokens = tokens
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.stride = self.seq_len + 1
        self.n_windows = max(0, (tokens.numel() - 1) // self.stride)
        if self.n_windows < 1:
            raise ValueError("token split too short for a non-repeating window")
        self.offsets = torch.arange(self.seq_len, device=tokens.device).unsqueeze(0)
        self.epoch = 0
        self.cursor = 0
        self.windows_seen = 0
        self._order = self._make_order(0)

    def _make_order(self, epoch: int) -> torch.Tensor:
        g = torch.Generator(device="cpu")
        g.manual_seed((self.seed * 1000003 + epoch * 9176 + 17) % (2**63 - 1))
        perm = torch.randperm(self.n_windows, generator=g, dtype=torch.int64)
        return perm.to(self.tokens.device)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cursor + self.batch_size > self.n_windows:
            self.epoch += 1
            self.cursor = 0
            self._order = self._make_order(self.epoch)
        idx = self._order[self.cursor : self.cursor + self.batch_size]
        self.cursor += self.batch_size
        self.windows_seen += self.batch_size
        starts = idx * self.stride
        x = self.tokens[starts.unsqueeze(1) + self.offsets]
        y = self.tokens[starts.unsqueeze(1) + self.offsets + 1]
        return x, y


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    val_tokens: torch.Tensor,
    batch_size: int,
    seq_len: int,
    use_bf16: bool,
    eval_batches: int = 20,
) -> float:
    """Deterministic validation loss across evenly spaced validation windows."""
    model.eval()
    device = val_tokens.device
    max_start = val_tokens.size(0) - seq_len - 1
    if max_start <= 0:
        raise ValueError("validation split too short for seq_len")
    eval_batches = max(1, int(eval_batches))
    # Keep the original PTPT evaluation grid so numbers remain comparable with
    # the archived results in ../results and ../ptpt/results.
    step = max(1, max_start // eval_batches)
    offsets = torch.arange(seq_len, device=device).unsqueeze(0)
    batch_offsets = torch.arange(batch_size, device=device)
    total, count = 0.0, 0
    for start in range(0, min(max_start, eval_batches * step), step):
        starts = (start + batch_offsets).clamp(max=max_start - 1)
        x = val_tokens[starts.unsqueeze(1) + offsets]
        y = val_tokens[starts.unsqueeze(1) + offsets + 1]
        with torch.amp.autocast(
            "cuda", dtype=torch.bfloat16, enabled=bool(use_bf16 and device.type == "cuda")
        ):
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1)
            )
        total += float(loss.item())
        count += 1
    return total / max(1, count)
