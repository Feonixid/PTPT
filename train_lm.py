"""
Train a GPT-style Language Model on TinyStories or WikiText-2 using PTPT-TopK,
PTPT-4Bit, BitNet b1.58 (STE+Adam), TBP Votes, or FP32.
"""

import argparse
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

from ptpt import (
    BitLinearSTE,
    PTPT4BitLinear,
    PTPTTopKLinear,
    ProgressiveTritPlaneLinear,
    VoteCounterTernaryLinear,
    annealing_schedule,
)


def make_linear(in_f: int, out_f: int, method: str) -> nn.Module:
    if method == "fp32":
        return nn.Linear(in_f, out_f, bias=False)
    if method == "bitnet_ste":
        return BitLinearSTE(in_f, out_f, bias=False)
    if method == "tbp_votes":
        return VoteCounterTernaryLinear(in_f, out_f, bias=False, threshold=16)
    if method == "ptpt_topk":
        return PTPTTopKLinear(in_f, out_f, bias=False, num_planes=3)
    if method == "ptpt_4bit":
        return PTPT4BitLinear(in_f, out_f, bias=False, num_planes=3)
    raise ValueError(f"Unknown method: {method}")


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, method: str):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = make_linear(dim, 3 * dim, method)
        self.proj = make_linear(dim, dim, method)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=True)
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, method: str):
        super().__init__()
        self.ln1 = nn.RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, n_heads, method)
        self.ln2 = nn.RMSNorm(dim)
        self.ff1 = make_linear(dim, 4 * dim, method)
        self.ff2 = make_linear(4 * dim, dim, method)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.ff2(F.silu(self.ff1(self.ln2(x))))


class MiniBitGPT(nn.Module):
    def __init__(self, vocab_size: int, method: str, dim: int = 384, depth: int = 6, n_heads: int = 6, max_seq_len: int = 256):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(max_seq_len, dim)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(dim, n_heads, method) for _ in range(depth)])
        self.ln_f = nn.RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, T = idx.shape
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.ln_f(x))


def load_tokens(dataset: str, cache_dir: str = "data"):
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{dataset}_tokens.pt")
    if os.path.exists(cache_path):
        return torch.load(cache_path)

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    if dataset == "tinystories":
        def stream_split(split: str, limit: int):
            ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
            ids = []
            for ex in ds:
                ids.extend(tokenizer.encode(ex["text"]) + [tokenizer.eos_token_id])
                if len(ids) >= limit:
                    break
            return torch.tensor(ids[:limit], dtype=torch.int32)
        data = {"train": stream_split("train", 30_000_000), "val": stream_split("validation", 500_000), "vocab_size": tokenizer.vocab_size}
    elif dataset == "wikitext2":
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
        def tok_split(split: str):
            ids = []
            for t in ds[split]["text"]:
                if t.strip():
                    ids.extend(tokenizer.encode(t) + [tokenizer.eos_token_id])
            return torch.tensor(ids, dtype=torch.int32)
        data = {"train": tok_split("train"), "val": tok_split("validation"), "vocab_size": tokenizer.vocab_size}
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    torch.save(data, cache_path)
    return data


def get_batch(tokens: torch.Tensor, batch_size: int, seq_len: int):
    ix = torch.randint(0, tokens.size(0) - seq_len - 1, (batch_size,), device=tokens.device)
    offsets = torch.arange(seq_len, device=tokens.device).unsqueeze(0)
    return tokens[ix.unsqueeze(1) + offsets].long(), tokens[ix.unsqueeze(1) + offsets + 1].long()


@torch.no_grad()
def evaluate(model: nn.Module, val_tokens: torch.Tensor, batch_size: int, seq_len: int, use_bf16: bool, eval_batches: int = 20) -> float:
    model.eval()
    max_start = val_tokens.size(0) - seq_len - 1
    step = max(1, max_start // eval_batches)
    offsets = torch.arange(seq_len, device=val_tokens.device).unsqueeze(0)
    total_loss, count = 0.0, 0
    for i in range(0, min(max_start, eval_batches * step), step):
        starts = torch.tensor([min(max_start - 1, i + b) for b in range(batch_size)], device=val_tokens.device)
        x = val_tokens[starts.unsqueeze(1) + offsets].long()
        y = val_tokens[starts.unsqueeze(1) + offsets + 1].long()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(x)
            total_loss += F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item()
        count += 1
    return total_loss / max(1, count)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="ptpt_topk", choices=["fp32", "bitnet_ste", "tbp_votes", "ptpt_topk", "ptpt_4bit"])
    p.add_argument("--dataset", default="tinystories", choices=["tinystories", "wikitext2"])
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--lr-adam", type=float, default=6e-4)
    p.add_argument("--lr-disc", type=float, default=0.03)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load_tokens(args.dataset)
    train_gpu, val_gpu, vocab_size = data["train"].to(device), data["val"].to(device), data["vocab_size"]

    model = MiniBitGPT(vocab_size, args.method, dim=args.dim, depth=args.depth, n_heads=args.heads, max_seq_len=args.seq_len).to(device)
    cont_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(cont_params, lr=args.lr_adam, weight_decay=0.1, betas=(0.9, 0.95))
    discrete_layers = [m for m in model.modules() if isinstance(m, ProgressiveTritPlaneLinear)]

    t0 = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        progress = (step - 1) / max(1, args.steps - 1)
        cos_mult = min(1.0, step / max(1, int(0.05 * args.steps))) * max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in optimizer.param_groups:
            pg["lr"] = args.lr_adam * cos_mult

        if args.method.startswith("ptpt_"):
            b1, b2 = annealing_schedule(progress)
            for dl in discrete_layers:
                dl.set_annealing(b1, b2)

        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x, y = get_batch(train_gpu, args.batch_size, args.seq_len)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                loss = F.cross_entropy(model(x).view(-1, vocab_size), y.view(-1)) / args.grad_accum
            loss.backward()

        torch.nn.utils.clip_grad_norm_(cont_params, 1.0)
        optimizer.step()
        for dl in discrete_layers:
            dl.step_discrete(lr=args.lr_disc * cos_mult)

        if step % 250 == 0 or step == args.steps:
            val_loss = evaluate(model, val_gpu, args.batch_size, args.seq_len, args.bf16)
            active_k = discrete_layers[0].active_planes if discrete_layers else 1
            print(f"[{args.method}] step={step:04d}/{args.steps} | val_loss={val_loss:.4f} | ppl={math.exp(min(20.0, val_loss)):.2f} | planes={active_k} | t={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
