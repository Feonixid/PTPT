# PTPT v2.1: Effective-Rank Self-Gated Spectral Voting (`PTPT-Ortho-Pre`)

Code, publication figures, verified 36-run summary tables, and LaTeX paper source for:

> **PTPT-Ortho-Pre: Effective-Rank Self-Gated Spectral Voting for Master-Free 1.58-Bit Language Model Pre-Training at 150M Scale**  
> Laerti Shabani (December 2026)

`PTPT-Ortho-Pre` trains 1.58-bit ternary language models (`152.48M` total / `100.74M` ternary backbone params) from scratch with no master weights, no momentum buffer, and zero extra persistent state bytes (exact `1.584963` bits/weight).

## Full Results (36/36 Completed Runs: 3 Seeds × 3 Datasets × 4 Methods)

All runs use strictly non-repeating streams (`stream_epochs = 0`), seeds `{42, 123, 456}`, `MiniBitGPT` (`dim=1024, depth=8, heads=16, batch=32, seq=256`), and an NVIDIA RTX 5060 Ti 16 GB.

### `fineweb_edu_180m` — 20,000 steps (`163.84M` unique tokens)

| Method | `val_ppl` (mean ± std) | Per-seed (`42, 123, 456`) | `val_loss` | `train_loss` | `ms/step` | `tok/s` | Avg VRAM | Peak VRAM | Static State |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` (16b ref.) | 66.42 ± 0.54 | `65.90, 66.98, 66.37` | 4.1959 | 4.0239 | 316.4 | 25,895 | 4,570.9 MB | 10,563.7 MB | 1,828.9 MB |
| **`PTPT-Ortho-Pre`** | **72.47 ± 0.63** | `71.87, 72.41, 73.13` | **4.2831** | **4.1219** | 374.3 | 21,886 | 3,244.2 MB | 10,835.5 MB | 837.5 MB |
| `bitnet_ste` (official) | 74.29 ± 0.26 | `74.03, 74.29, 74.55` | 4.3080 | 4.1474 | 544.6 | 15,043 | 4,570.7 MB | 12,996.3 MB | 1,828.9 MB |
| `ptpt_orig` (`K=3→2→1`) | 169.22 ± 47.93 | `223.70, 133.52, 150.46` | 5.1061 | 4.9627 | **328.2** | **24,960** | **3,243.8 MB** | **10,835.1 MB** | **837.2 MB** |

- vs `bitnet_ste`: `-1.82 ppl (-2.45%)`, `1.45×` faster, `-2,160.8 MB` peak VRAM, `-1,326.5 MB` avg VRAM, `2.18×` smaller static state.
- vs `ptpt_orig`: `-96.76 ppl (-57.18%)`, `75.9×` lower seed std.
- vs `bf16`: `+6.05 ppl (+9.11%)` at `10.1×` smaller packed backbone (`19.9 MB` vs `201.3 MB`).

### `fineweb_general` — 10,000 steps (`81.92M` unique tokens)

| Method | `val_ppl` (mean ± std) | Per-seed (`42, 123, 456`) | `val_loss` | `train_loss` | `ms/step` | `tok/s` | Avg VRAM | Peak VRAM | Static State |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` (16b ref.) | 113.86 ± 1.60 | `113.20, 112.70, 115.69` | 4.7349 | 4.6130 | 313.7 | 26,116 | 3,949.2 MB | 9,941.2 MB | 1,828.9 MB |
| **`PTPT-Ortho-Pre`** | **115.43 ± 0.92** | `116.13, 115.76, 114.39` | **4.7486** | **4.6252** | 385.7 | 21,242 | 2,624.4 MB | 10,215.7 MB | 837.5 MB |
| `bitnet_ste` (official) | 125.83 ± 0.86 | `126.26, 124.83, 126.39` | 4.8349 | 4.7221 | 531.5 | 15,414 | 3,949.2 MB | 12,374.4 MB | 1,828.9 MB |
| `ptpt_orig` (`K=3→2→1`) | 189.78 ± 12.32 | `200.25, 192.90, 176.20` | 5.2445 | 5.1616 | **324.5** | **25,243** | **2,624.0 MB** | **10,215.3 MB** | **837.2 MB** |

- vs `bitnet_ste`: `-10.40 ppl (-8.26%)`, `1.38×` faster, `-2,158.7 MB` peak VRAM, `-1,324.8 MB` avg VRAM, `2.18×` smaller static state.
- vs `ptpt_orig`: `-74.36 ppl (-39.18%)`, `13.4×` lower seed std.
- vs `bf16`: `+1.57 ppl (+1.38%)`.

### `wikitext103` — 10,000 steps (`81.92M` unique tokens)

| Method | `val_ppl` (mean ± std) | Per-seed (`42, 123, 456`) | `val_loss` | `train_loss` | `ms/step` | `tok/s` | Avg VRAM | Peak VRAM | Static State |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` (16b ref.) | 45.91 ± 0.43 | `45.43, 46.26, 46.03` | 3.8266 | 3.9257 | 312.7 | 26,200 | 3,949.2 MB | 9,941.2 MB | 1,828.9 MB |
| **`PTPT-Ortho-Pre`** | **48.32 ± 0.17** | `48.36, 48.47, 48.14` | **3.8779** | **3.9649** | 368.3 | 22,243 | 2,624.4 MB | 10,215.7 MB | 837.5 MB |
| `bitnet_ste` (official) | 53.79 ± 0.18 | `53.63, 53.77, 53.98` | 3.9851 | 4.0729 | 529.0 | 15,485 | 3,949.2 MB | 12,374.4 MB | 1,828.9 MB |
| `ptpt_orig` (`K=3→2→1`) | 65.08 ± 1.16 | `64.50, 64.32, 66.42` | 4.1755 | 4.2837 | **322.8** | **25,382** | **2,624.0 MB** | **10,215.3 MB** | **837.2 MB** |

- vs `bitnet_ste`: `-5.47 ppl (-10.17%)`, `1.44×` faster, `-2,158.7 MB` peak VRAM, `-1,324.8 MB` avg VRAM, `2.18×` smaller static state.
- vs `ptpt_orig`: `-16.76 ppl (-25.75%)`, `6.8×` lower seed std.
- vs `bf16`: `+2.42 ppl (+5.26%)`.

## Repository Layout

```text
ptptv2.1/
├── paper/
│   ├── main.tex                    # Complete LaTeX paper source
│   ├── fig1_20k_curves.png         # 3-seed FineWeb-Edu 20k curves + zoom
│   ├── fig2_multidataset_bars.png  # 3-dataset × 4-method bar comparison
│   ├── fig3_ortho_ablation.png     # Orthogonalization ablation ladder
│   ├── fig4_efficiency_pareto.png  # Latency vs. PPL & memory breakdown (GiB)
│   └── fig5_multidataset_curves.png# 3-seed curves for FineWeb-General & WT-103
├── ptpt/                           # Core library (bitnet.py untouched)
├── results/
│   ├── summary.json                # Aggregated 36-run metrics (mean ± std, per-seed)
│   └── summary.md                  # Markdown summary table
├── scripts/
│   ├── plot_paper_v2.py            # Regenerates paper/fig1..fig5.png
│   └── test_ortho.py               # Unit tests for PTPT-Ortho-Pre (6/6 passing)
├── pyproject.toml
├── train.py
└── README.md
```

## Quickstart

```bash
python -m pytest scripts/test_ortho.py -v
python scripts/plot_paper_v2.py   # run from ptpt_v2/

python train.py --methods ptpt_topk --datasets fineweb_edu_180m --seeds 42 \
  --dim 1024 --depth 8 --heads 16 --batch-size 32 --seq-len 256 --steps 20000 \
  --lr-adam 6e-4 --lr-disc 0.0225 --bf16 --schedule late --ptpt-stagger-frac 0.12 \
  --num-planes 1 --ptpt-col-scale --ptpt-k1-thresh-start 12 --ptpt-k1-thresh-end 64 \
  --ptpt-k1-thresh-schedule inv_lr --ptpt-ortho-steps 2 --ptpt-ortho-blend 0.5 \
  --ptpt-ortho-eff-rank-thresh 0.025 --ptpt-ortho-pre-vcol --ptpt-ortho-gate-every 16 \
  --data-sampling stream
```
## Zenodo

Paper-DOI → [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25731136-blue)](https://doi.org/10.5281/zenodo.25731136)

Software-DOI → [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25643096-blue)](https://doi.org/10.5281/zenodo.25643096)

## Citation

If you find this paper or codebase useful in your research, please cite the paper:

```bibtex
@article{shabani2026ptpt,
  title={PTPT-Ortho-Pre: Effective-Rank Self-Gated Spectral Voting for Master-Free 1.58-Bit Language Model Pre-Training},
  author={Shabani, Laerti},
  journal={Zenodo},
  year={2026},
  doi={10.5281/zenodo.25731136},
  url={https://doi.org/10.5281/zenodo.25731136}
}
```

## License

Mit license.
