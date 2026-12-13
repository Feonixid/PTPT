"""
Train a Ternary MLP-Mixer on CIFAR-10 using PTPT-TopK, PTPT-4Bit, BitNet STE,
TBP Votes, or FP32.
"""

import argparse
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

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


class MixerBlock(nn.Module):
    def __init__(self, num_patches: int, dim: int, method: str):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.tok1 = make_linear(num_patches, num_patches * 2, method)
        self.tok2 = make_linear(num_patches * 2, num_patches, method)
        self.norm2 = nn.LayerNorm(dim)
        self.ch1 = make_linear(dim, dim * 4, method)
        self.ch2 = make_linear(dim * 4, dim, method)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.tok2(F.gelu(self.tok1(self.norm1(x).transpose(1, 2)))).transpose(1, 2)
        x = x + y
        return x + self.ch2(F.gelu(self.ch1(self.norm2(x))))


class TernaryMLPMixer(nn.Module):
    def __init__(self, method: str, dim: int = 192, depth: int = 4, patch_size: int = 4):
        super().__init__()
        num_patches = (32 // patch_size) ** 2
        self.patch_size = patch_size
        self.stem = nn.Linear(3 * patch_size * patch_size, dim)
        self.blocks = nn.ModuleList([MixerBlock(num_patches, dim, method) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 10)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        p = self.patch_size
        B, C, _, _ = img.shape
        x = img.unfold(2, p, p).unfold(3, p, p).permute(0, 2, 3, 1, 4, 5).reshape(B, -1, C * p * p)
        x = self.stem(x)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x).mean(dim=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="ptpt_topk", choices=["fp32", "bitnet_ste", "tbp_votes", "ptpt_topk", "ptpt_4bit"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr-adam", type=float, default=1e-3)
    p.add_argument("--lr-disc", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw_train = torchvision.datasets.CIFAR10(root="data", train=True, download=True)
    raw_test = torchvision.datasets.CIFAR10(root="data", train=False, download=True)
    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616], device=device).view(1, 3, 1, 1)

    train_x = (torch.from_numpy(raw_train.data).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0 - mean) / std
    train_y = torch.tensor(raw_train.targets, device=device, dtype=torch.long)
    test_x = (torch.from_numpy(raw_test.data).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0 - mean) / std
    test_y = torch.tensor(raw_test.targets, device=device, dtype=torch.long)

    model = TernaryMLPMixer(args.method).to(device)
    cont_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(cont_params, lr=args.lr_adam, weight_decay=0.05)
    discrete_layers = [m for m in model.modules() if isinstance(m, ProgressiveTritPlaneLinear)]

    total_steps = args.epochs * math.ceil(train_x.size(0) / args.batch_size)
    step, t0 = 0, time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(train_x.size(0), device=device)
        for i in range(0, train_x.size(0), args.batch_size):
            imgs, labels = train_x[perm[i : i + args.batch_size]], train_y[perm[i : i + args.batch_size]]
            padded = F.pad(imgs, (4, 4, 4, 4), mode="reflect")
            ox, oy = torch.randint(0, 9, (1,)).item(), torch.randint(0, 9, (1,)).item()
            imgs = padded[:, :, ox : ox + 32, oy : oy + 32]
            if torch.rand(1).item() < 0.5:
                imgs = imgs.flip(-1)

            progress = step / max(1, total_steps - 1)
            cos_mult = max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))
            for pg in optimizer.param_groups:
                pg["lr"] = args.lr_adam * cos_mult
            if args.method.startswith("ptpt_"):
                b1, b2 = annealing_schedule(progress)
                for dl in discrete_layers:
                    dl.set_annealing(b1, b2)

            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(imgs), labels)
            loss.backward()
            optimizer.step()
            for dl in discrete_layers:
                dl.step_discrete(lr=args.lr_disc * cos_mult)
            step += 1

        model.eval()
        with torch.no_grad():
            correct = sum((model(test_x[j : j + 512]).argmax(-1) == test_y[j : j + 512]).sum().item() for j in range(0, test_x.size(0), 512))
        acc = 100.0 * correct / test_x.size(0)
        print(f"[{args.method}] epoch={epoch:02d}/{args.epochs} | test_acc={acc:.2f}% | t={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
