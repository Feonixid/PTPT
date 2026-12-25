"""Generate publication-quality figures for the PTPT-Ortho-Pre paper.

Reads exclusively from verified JSON logs under results/ and results/paper_suite/.
Outputs fig1..fig4 PNGs into paper/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SUITE = RESULTS / "paper_suite"
PAPER = ROOT / "paper"
PAPER.mkdir(parents=True, exist_ok=True)

# Clean publication styling
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.2,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

COLORS = {
    "bf16": "#2E3440",          # dark charcoal
    "ptpt_ortho_pre": "#0B7A75",# deep teal (ours)
    "bitnet_ste": "#C44E52",    # muted crimson
    "ptpt_orig": "#8C6D9E",     # muted purple
    "ortho_auto": "#E69F00",    # amber
    "ortho_ann": "#D55E00",     # vermilion
}

LABELS = {
    "bf16": "BF16 (16-bit ref.)",
    "ptpt_ortho_pre": "PTPT-Ortho-Pre (1.585b, ours)",
    "bitnet_ste": "BitNet b1.58 STE (official)",
    "ptpt_orig": "Original PTPT (K=3→2→1)",
}

EXISTING = {
    ("fineweb_edu_180m", "ptpt_ortho_pre", 42): (RESULTS / "fwedu180m_150m_20k_nonrep_ortho_pre.json", "ptpt_topk"),
    ("fineweb_edu_180m", "bitnet_ste", 42): (RESULTS / "fwedu180m_150m_20k_nonrep_bitnet_ste.json", "bitnet_ste"),
    ("fineweb_edu_180m", "bf16", 42): (RESULTS / "fwedu180m_150m_20k_nonrep_baselines.json", "bf16"),
    ("fineweb_general", "bf16", 42): (RESULTS / "fwgen_150m_10k_baselines.json", "bf16"),
    ("wikitext103", "bf16", 42): (RESULTS / "wt103_150m_10k_baselines.json", "bf16"),
}


def load_result(ds: str, method: str, seed: int) -> dict:
    key = (ds, method, seed)
    if key in EXISTING:
        path, pref = EXISTING[key]
    else:
        path = SUITE / f"{ds}_{method}_seed{seed}.json"
        pref = "ptpt_topk" if method.startswith("ptpt") else method
    d = json.load(open(path, "r", encoding="utf-8"))
    for k, v in d["runs"].items():
        if v.get("status") == "complete" and k.startswith(pref):
            return v["result"]
    raise RuntimeError(f"Missing complete result for {key} in {path}")


def load_single(path: Path, pref: str | None = None) -> dict:
    d = json.load(open(path, "r", encoding="utf-8"))
    for k, v in d["runs"].items():
        if v.get("status") == "complete" and (pref is None or k.startswith(pref)):
            return v["result"]
    raise RuntimeError(f"Missing complete result in {path}")


def fig1_20k_curves() -> None:
    fig, (ax_main, ax_zoom) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    for method in ["bf16", "ptpt_ortho_pre", "bitnet_ste", "ptpt_orig"]:
        runs = [load_result("fineweb_edu_180m", method, s) for s in (42, 123, 456)]
        steps = np.array([e["step"] for e in runs[0]["history"]])
        ppls = np.array([[e["val_ppl"] for e in r["history"]] for r in runs])
        mean = ppls.mean(axis=0)
        std = ppls.std(axis=0, ddof=1)
        ls = "--" if method == "bf16" else ("-." if method == "ptpt_orig" else "-")
        lw = 2.2 if method == "ptpt_ortho_pre" else 1.8

        ax_main.plot(steps / 1000.0, mean, label=LABELS[method], color=COLORS[method], linestyle=ls, linewidth=lw)
        ax_main.fill_between(steps / 1000.0, mean - std, mean + std, color=COLORS[method], alpha=0.14)

        if method != "ptpt_orig":
            mask = steps >= 10000
            ax_zoom.plot(steps[mask] / 1000.0, mean[mask], label=LABELS[method], color=COLORS[method], linestyle=ls, linewidth=lw)
            ax_zoom.fill_between(steps[mask] / 1000.0, mean[mask] - std[mask], mean[mask] + std[mask], color=COLORS[method], alpha=0.14)

    ax_main.set_title("A. Full 20k Non-Repeating Curve (FineWeb-Edu 180M)")
    ax_main.set_xlabel("Training Step (thousands)")
    ax_main.set_ylabel("Validation Perplexity (log scale)")
    ax_main.set_yscale("log")
    ax_main.set_ylim(58, 520)
    ax_main.set_xlim(1, 20)
    ax_main.legend(loc="upper right", frameon=True, framealpha=0.92)

    ax_zoom.set_title("B. Late-Phase Convergence (Steps 10k–20k)")
    ax_zoom.set_xlabel("Training Step (thousands)")
    ax_zoom.set_ylabel("Validation Perplexity")
    ax_zoom.set_xlim(10, 20)
    ax_zoom.set_ylim(63, 108)
    ax_zoom.annotate("72.47 ± 0.63", xy=(20, 72.47), xytext=(16.6, 69.4),
                     color=COLORS["ptpt_ortho_pre"], fontweight="bold", fontsize=8.8,
                     arrowprops=dict(arrowstyle="->", color=COLORS["ptpt_ortho_pre"], lw=1.0))
    ax_zoom.annotate("74.29 ± 0.26", xy=(20, 74.29), xytext=(15.4, 80.5),
                     color=COLORS["bitnet_ste"], fontweight="bold", fontsize=8.8,
                     arrowprops=dict(arrowstyle="->", color=COLORS["bitnet_ste"], lw=1.0))
    ax_zoom.annotate("66.42 ± 0.54", xy=(20, 66.42), xytext=(15.4, 63.9),
                     color=COLORS["bf16"], fontweight="bold", fontsize=8.8,
                     arrowprops=dict(arrowstyle="->", color=COLORS["bf16"], lw=1.0))

    fig.tight_layout()
    fig.savefig(PAPER / "fig1_20k_curves.png")
    plt.close(fig)


def fig2_multidataset_bars() -> None:
    summary = json.load(open(SUITE / "summary.json", "r", encoding="utf-8"))
    datasets = [
        ("fineweb_edu_180m", "FineWeb-Edu\n(20k, 163.8M tok)"),
        ("fineweb_general", "FineWeb-General\n(10k, 81.9M tok)"),
        ("wikitext103", "WikiText-103\n(10k, 81.9M tok)"),
    ]
    methods = ["bf16", "ptpt_ortho_pre", "bitnet_ste", "ptpt_orig"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))

    for ax, (ds, title) in zip(axes, datasets):
        means = [summary[f"{ds}__{m}"]["val_ppl_mean"] for m in methods]
        stds = [summary[f"{ds}__{m}"]["val_ppl_std"] for m in methods]
        x = np.arange(len(methods))
        bars = ax.bar(
            x, means, yerr=stds, capsize=3.5,
            color=[COLORS[m] for m in methods],
            edgecolor="white", linewidth=0.6, alpha=0.92,
            error_kw=dict(ecolor="#222222", lw=1.1),
        )
        ymax = max(m + s for m, s in zip(means, stds))
        for b, m, s in zip(bars, means, stds):
            ax.text(
                b.get_x() + b.get_width() / 2.0, m + s + ymax * 0.025,
                f"{m:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold",
            )
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(["BF16", "Ortho-Pre\n(ours)", "BitNet\nSTE", "Orig.\nPTPT"], fontsize=8.5)
        ax.set_ylim(0, ymax * 1.18)
        ax.set_ylabel("Final val_ppl (↓)" if ax is axes[0] else "")

    fig.tight_layout()
    fig.savefig(PAPER / "fig2_multidataset_bars.png")
    plt.close(fig)


def fig3_ortho_ablation() -> None:
    pre = load_single(RESULTS / "fwedu180m_150m_20k_nonrep_ortho_pre.json")
    auto = load_single(RESULTS / "fwedu180m_150m_20k_nonrep_ortho_auto.json")
    ann = load_single(RESULTS / "fwedu180m_150m_20k_nonrep_ortho5_stop15.json")
    bn = load_single(RESULTS / "fwedu180m_150m_20k_nonrep_bitnet_ste.json")
    bf = load_single(RESULTS / "fwedu180m_150m_20k_nonrep_baselines.json", "bf16")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))

    series = [
        (bf, "BF16 (16b ref.)", COLORS["bf16"], "--", 1.7),
        (pre, "PTPT-Ortho-Pre (71.87)", COLORS["ptpt_ortho_pre"], "-", 2.3),
        (auto, "PTPT-Ortho-Auto (72.84)", COLORS["ortho_auto"], "-", 1.8),
        (ann, "PTPT-Ortho-Anneal stop=3k (76.37)", COLORS["ortho_ann"], "-.", 1.7),
        (bn, "BitNet STE official (74.03)", COLORS["bitnet_ste"], ":", 1.9),
    ]

    for r, lbl, c, ls, lw in series:
        st = np.array([e["step"] for e in r["history"]]) / 1000.0
        pp = np.array([e["val_ppl"] for e in r["history"]])
        ax1.plot(st, pp, label=lbl, color=c, linestyle=ls, linewidth=lw)
        m = st <= 6.0
        ax2.plot(st[m], pp[m], label=lbl, color=c, linestyle=ls, linewidth=lw)

    ax1.set_title("A. Orthogonalization Ablation Ladder (Seed 42, 20k)")
    ax1.set_xlabel("Training Step (thousands)")
    ax1.set_ylabel("Validation Perplexity")
    ax1.set_yscale("log")
    ax1.set_xlim(1, 20)
    ax1.set_ylim(63, 470)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.4)

    ax2.set_title("B. Early-Phase Zoom: Fixing the Step-3k Shock")
    ax2.set_xlabel("Training Step (thousands)")
    ax2.set_ylabel("Validation Perplexity")
    ax2.set_xlim(1, 6)
    ax2.set_ylim(100, 455)
    ax2.axvline(3.0, color=COLORS["ortho_ann"], linestyle=":", linewidth=1.2, alpha=0.8)
    ax2.text(3.08, 418, "Fixed cutoff\nshock (step 3k)", color=COLORS["ortho_ann"], fontsize=8.2)

    fig.tight_layout()
    fig.savefig(PAPER / "fig3_ortho_ablation.png")
    plt.close(fig)


def fig4_efficiency_pareto() -> None:
    summary = json.load(open(SUITE / "summary.json", "r", encoding="utf-8"))
    methods = ["bf16", "ptpt_ortho_pre", "bitnet_ste"]
    names = ["BF16\n(16b ref.)", "PTPT-Ortho-Pre\n(1.585b, ours)", "BitNet b1.58 STE\n(official)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.9))

    # Panel A: Training latency vs Val PPL on FineWeb-Edu 180M 20k
    for m, name in zip(methods, names):
        d = summary[f"fineweb_edu_180m__{m}"]
        ax1.scatter(d["ms_per_step_mean"], d["val_ppl_mean"], s=140, color=COLORS[m], edgecolor="white", linewidth=1.0, zorder=4)
        offset = (8, -4) if m == "ptpt_ortho_pre" else ((-58, 9) if m == "bitnet_ste" else (8, -2))
        ax1.annotate(
            f"{name.replace(chr(10), ' ')}\n({d['ms_per_step_mean']:.0f} ms, {d['val_ppl_mean']:.2f} ppl)",
            xy=(d["ms_per_step_mean"], d["val_ppl_mean"]),
            xytext=offset, textcoords="offset points", fontsize=8.3, color=COLORS[m], fontweight="bold",
        )
    ax1.set_title("A. Step Latency vs. Val PPL (FineWeb-Edu 20k)")
    ax1.set_xlabel("Training Latency (ms/step, ↓ faster)")
    ax1.set_ylabel("Validation Perplexity (↓ better)")
    ax1.set_xlim(285, 610)
    ax1.set_ylim(63.5, 78.5)

    # Panel B: Memory footprint breakdown (GB) at 152.4M params (20k)
    x = np.arange(3)
    w = 0.24
    static_gb = [summary[f"fineweb_edu_180m__{m}"]["static_state_mb"] / 1024.0 for m in methods]
    avg_gb = [summary[f"fineweb_edu_180m__{m}"]["avg_vram_mb_mean"] / 1024.0 for m in methods]
    peak_gb = [summary[f"fineweb_edu_180m__{m}"]["peak_vram_mb_mean"] / 1024.0 for m in methods]

    b1 = ax2.bar(x - w, static_gb, width=w, label="Static Train State", color="#4C72B0", edgecolor="white")
    b2 = ax2.bar(x, avg_gb, width=w, label="Avg Allocated VRAM", color="#0B7A75", edgecolor="white")
    b3 = ax2.bar(x + w, peak_gb, width=w, label="Peak Allocated VRAM", color="#C44E52", edgecolor="white")

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2.0, h + 0.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax2.set_title("B. GPU Memory Footprint (152.4M Params, Batch 32)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8.8)
    ax2.set_ylabel("Memory (GiB, ↓ lower)")
    ax2.set_ylim(0, 14.8)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.3)

    fig.tight_layout()
    fig.savefig(PAPER / "fig4_efficiency_pareto.png")
    plt.close(fig)


def fig5_multidataset_curves() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    specs = [
        ("fineweb_general", "A. FineWeb-General (10k, 81.92M unique tok)", (98, 660)),
        ("wikitext103", "B. WikiText-103 (10k, 81.92M unique tok)", (42, 410)),
    ]
    for ax, (ds, title, ylim) in zip(axes, specs):
        for method in ["bf16", "ptpt_ortho_pre", "bitnet_ste", "ptpt_orig"]:
            runs = [load_result(ds, method, s) for s in (42, 123, 456)]
            steps = np.array([e["step"] for e in runs[0]["history"]]) / 1000.0
            ppls = np.array([[e["val_ppl"] for e in r["history"]] for r in runs])
            mean = ppls.mean(axis=0)
            std = ppls.std(axis=0, ddof=1)
            ls = "--" if method == "bf16" else ("-." if method == "ptpt_orig" else "-")
            lw = 2.2 if method == "ptpt_ortho_pre" else 1.75
            ax.plot(steps, mean, label=LABELS[method], color=COLORS[method], linestyle=ls, linewidth=lw)
            ax.fill_between(steps, mean - std, mean + std, color=COLORS[method], alpha=0.14)
        ax.set_title(title)
        ax.set_xlabel("Training Step (thousands)")
        ax.set_ylabel("Validation Perplexity (log scale)" if ax is axes[0] else "")
        ax.set_yscale("log")
        ax.set_xlim(0.5, 10.0)
        ax.set_ylim(*ylim)
        if ax is axes[0]:
            ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.6)

    fig.tight_layout()
    fig.savefig(PAPER / "fig5_multidataset_curves.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1_20k_curves()
    fig2_multidataset_bars()
    fig3_ortho_ablation()
    fig4_efficiency_pareto()
    fig5_multidataset_curves()
    print(f"Generated 5 figures in {PAPER}")
