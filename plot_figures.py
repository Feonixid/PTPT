"""
Generate all publication figures for the PTPT paper from raw JSON results.
Outputs:
  - paper/fig1_tinystories.png  (3-seed mean +/- std validation perplexity on TinyStories)
  - paper/fig2_ablations.png    (Left: K=1,2,3 plane-count ablation; Right: CIFAR-10 update-rule ablation)
  - paper/fig3_vram_speed.png   (Left: 85M-backbone static & peak VRAM; Right: 10.6M step latency)
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt


def make_fig1(res_dir: str, out_dir: str):
    with open(os.path.join(res_dir, "tinystories_multiseed.json"), "r") as f:
        data = json.load(f)

    methods = [
        ("ptpt_topk", "PTPT-TopK (int8, 1.75->1.25 B/param)", "#d62728", "-"),
        ("ptpt_4bit", "PTPT-4Bit (packed int4, 1.25->0.75 B/param)", "#9467bd", "-"),
        ("bitnet_ste", "BitNet b1.58 STE+Adam (FP32 master, 12 B/param)", "#1f77b4", "--"),
        ("tbp_votes", "TBP Votes (1-plane, 1.25 B/param)", "#2ca02c", "-"),
    ]

    plt.figure(figsize=(8.2, 4.8), dpi=200)
    for m, label, color, ls in methods:
        runs = [data[f"{m}_seed{s}"]["history"] for s in (42, 123, 456)]
        steps = [h["step"] for h in runs[0]]
        mat = np.array([[h["val_ppl"] for h in r] for r in runs])
        mean = mat.mean(axis=0)
        std = mat.std(axis=0, ddof=1)
        lw = 2.4 if m.startswith("ptpt_") else 1.8
        plt.plot(steps, mean, label=f"{label} ({mean[-1]:.2f}±{std[-1]:.2f})", color=color, linewidth=lw, linestyle=ls)
        plt.fill_between(steps, mean - std, mean + std, color=color, alpha=0.14)

    plt.axvline(x=1650, color="gray", linestyle=":", alpha=0.7, label="PTPT 3->2 collapse (55%)")
    plt.axvline(x=2550, color="black", linestyle=":", alpha=0.7, label="PTPT 2->1 collapse (85%)")
    plt.xlabel("Training step", fontsize=10.5)
    plt.ylabel("Validation perplexity (mean ± std, n=3)", fontsize=10.5)
    plt.title("TinyStories (30M tokens, 3 seeds): PTPT vs. BitNet STE and TBP", fontsize=11.5)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8.2, loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig1_tinystories.png"))
    plt.close()


def make_fig2(res_dir: str, out_dir: str):
    with open(os.path.join(res_dir, "tinystories_multiseed.json"), "r") as f:
        ms = json.load(f)
    with open(os.path.join(res_dir, "final_ablations.json"), "r") as f:
        abl = json.load(f)
    with open(os.path.join(res_dir, "cifar10_results.json"), "r") as f:
        c10 = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=200)

    # Left: Plane-count ablation (TinyStories, seed=42)
    k_labels = ["K=1\n(TBP)", "K=2->1\n(PTPT-2)", "K=3->2->1\n(PTPT-TopK)"]
    k_vals = [
        ms["tbp_votes_seed42"]["final_val_ppl"],
        abl["ptpt_2to1"]["final_val_ppl"],
        ms["ptpt_topk_seed42"]["final_val_ppl"],
    ]
    k_colors = ["#2ca02c", "#ff7f0e", "#d62728"]
    bars1 = ax1.bar(k_labels, k_vals, color=k_colors, width=0.52, edgecolor="#333333", linewidth=0.8)
    ax1.axhline(y=ms["bitnet_ste_seed42"]["final_val_ppl"], color="#1f77b4", linestyle="--", linewidth=1.4, label=f"BitNet STE ({ms['bitnet_ste_seed42']['final_val_ppl']:.2f})")
    for b, v in zip(bars1, k_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.18, f"{v:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 14.0)
    ax1.set_ylabel("Final validation perplexity (lower is better)", fontsize=10)
    ax1.set_title("Plane-count ablation (TinyStories, seed=42)", fontsize=11)
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8.5, loc="upper right")

    # Right: CIFAR-10 update-rule ablation
    c_order = ["dqt_sr_1plane", "ptpt_3to1_sr", "ptpt_3to1_eco", "eco_1plane", "ptpt_topk", "tbp_votes", "bitnet_ste"]
    c_names = ["DQT-SR\n(1-pl)", "PTPT-SR\n(3->1)", "PTPT-ECO\n(3->1)", "ECO\n(1-pl)", "PTPT-TopK\n(3->1)", "TBP\n(1-pl)", "BitNet\nSTE"]
    c_accs = [c10[k]["best_test_acc"] for k in c_order]
    c_cols = ["#8c564b", "#c49c94", "#9467bd", "#ff7f0e", "#d62728", "#2ca02c", "#1f77b4"]
    bars2 = ax2.bar(c_names, c_accs, color=c_cols, width=0.6, edgecolor="#333333", linewidth=0.8)
    for b, v in zip(bars2, c_accs):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3)
    ax2.set_ylim(45, 82)
    ax2.set_ylabel("Best CIFAR-10 test accuracy (%)", fontsize=10)
    ax2.set_title("Update-rule ablation (CIFAR-10 MLP-Mixer)", fontsize=11)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.tick_params(axis="x", labelsize=8.3)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig2_ablations.png"))
    plt.close()


def make_fig3(res_dir: str, out_dir: str):
    with open(os.path.join(res_dir, "scale_vram_85m.json"), "r") as f:
        vram = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=200)

    # Left: 85M-backbone static state vs peak VRAM
    m_order = ["ptpt_4bit", "ptpt_topk", "fp32", "bitnet_ste"]
    m_names = ["PTPT-4Bit\n(Ours)", "PTPT-TopK\n(Ours)", "FP32\nBaseline", "BitNet\nSTE"]
    static_mb = [vram[m]["total_static_mb"] for m in m_order]
    peak_mb = [vram[m]["peak_vram_mb"] for m in m_order]

    x = np.arange(len(m_order))
    w = 0.36
    b1 = ax1.bar(x - w / 2, static_mb, width=w, label="Static model + opt state (MB)", color="#4c72b0", edgecolor="#333333", linewidth=0.8)
    b2 = ax1.bar(x + w / 2, peak_mb, width=w, label="Peak GPU VRAM (MB)", color="#dd8452", edgecolor="#333333", linewidth=0.8)
    for b, v in zip(b1, static_mb):
        ax1.text(b.get_x() + b.get_width() / 2, v + 80, f"{v:.0f}", ha="center", va="bottom", fontsize=8.2)
    for b, v in zip(b2, peak_mb):
        ax1.text(b.get_x() + b.get_width() / 2, v + 80, f"{v:.0f}", ha="center", va="bottom", fontsize=8.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(m_names, fontsize=9)
    ax1.set_ylim(0, 6000)
    ax1.set_ylabel("Memory (MB)", fontsize=10)
    ax1.set_title("85M-backbone (123.75M total) memory footprint", fontsize=11)
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8.5, loc="upper left")

    # Right: Measured 100-step latency on RTX 5060 Ti (10.6M MiniBitGPT)
    s_labels = ["BitNet STE\n(BF16)", "PTPT-TopK\n(BF16+LUT)", "TBP Votes\n(BF16)", "FP32\nBaseline", "BitNet STE\n(FP32)", "PTPT-TopK\n(FP32, no LUT)"]
    s_ms = [147.2, 155.8, 158.9, 160.7, 204.5, 218.8]
    s_cols = ["#1f77b4", "#d62728", "#2ca02c", "#555555", "#7fa8d4", "#e88b8c"]
    bars = ax2.bar(s_labels, s_ms, color=s_cols, width=0.55, edgecolor="#333333", linewidth=0.8)
    for b, v in zip(bars, s_ms):
        ax2.text(b.get_x() + b.get_width() / 2, v + 3.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8.3)
    ax2.set_ylim(0, 250)
    ax2.set_ylabel("Step latency (ms / step)", fontsize=10)
    ax2.set_title("Training step latency (RTX 5060 Ti, batch=32)", fontsize=11)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.tick_params(axis="x", labelsize=8.0)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig3_vram_speed.png"))
    plt.close()


def make_fig4(res_dir: str, out_dir: str):
    with open(os.path.join(res_dir, "lm_10k_results.json"), "r") as f:
        data = json.load(f)

    order = ["ptpt_topk", "tbp_votes", "bitnet_ste", "fp32"]
    labels = {
        "ptpt_topk": "PTPT-TopK (Ours, best=156.96)",
        "tbp_votes": "TBP Votes (best=159.44)",
        "bitnet_ste": "BitNet STE+Adam (best=178.43)",
        "fp32": "FP32 Baseline (best=158.02 -> 1138.05)",
    }
    colors = {"ptpt_topk": "#d62728", "tbp_votes": "#2ca02c", "bitnet_ste": "#1f77b4", "fp32": "#222222"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)
    for k in order:
        hist = data[k]["history"]
        steps = [h["step"] for h in hist]
        val_l = [h["val_loss"] for h in hist]
        tr_l = [h["train_loss"] for h in hist]
        lw = 2.3 if k == "ptpt_topk" else 1.7
        ls = "--" if k in ("fp32", "bitnet_ste") else "-"
        ax1.plot(steps, val_l, label=labels[k], color=colors[k], linewidth=lw, linestyle=ls)
        ax2.plot(steps, tr_l, label=k, color=colors[k], linewidth=lw, linestyle=ls)

    ax1.axvline(x=5500, color="gray", linestyle=":", alpha=0.6)
    ax1.axvline(x=8500, color="black", linestyle=":", alpha=0.6)
    ax1.set_xlabel("Training step")
    ax1.set_ylabel("Validation loss (nats)")
    ax1.set_title("WikiText-2 10k steps: validation loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.0, loc="upper left")

    ax2.set_xlabel("Training step")
    ax2.set_ylabel("Training loss (nats)")
    ax2.set_title("WikiText-2 10k steps: training loss")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.0, loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig4_wikitext10k.png"))
    plt.close()


if __name__ == "__main__":
    base = os.path.dirname(__file__)
    res_dir = os.path.join(base, "results")
    out_dir = os.path.join(base, "paper")
    os.makedirs(out_dir, exist_ok=True)
    make_fig1(res_dir, out_dir)
    make_fig2(res_dir, out_dir)
    make_fig3(res_dir, out_dir)
    make_fig4(res_dir, out_dir)
    print("Generated fig1..fig4 in paper/")
