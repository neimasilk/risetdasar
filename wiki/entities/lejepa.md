---
type: entity
created: 2026-04-23
updated: 2026-04-23
sources: [lejepa]
tags: [model, jepa, vision, ssl, heuristic-free]
---

# LeJEPA

**Latent-Euclidean JEPA**. Recipe JEPA paling matang per Nov 2025 (Balestriero & LeCun). SIGReg + prediction loss, **heuristic-free**: no EMA, no stop-grad, no teacher-student, no scheduler, no register tokens.

## Model card

| Aspect | Value |
|---|---|
| Paper | arXiv:2511.08544, Nov 2025 |
| Code | https://github.com/rbalestr-lab/lejepa |
| Architectures validated | 60+ (ViT, ResNet, ConvNeXt, MaxViT, Swin, EfficientNet, Inception, LeViT) |
| Datasets | ImageNet-1K, ImageNet-100, ImageNet-10, Galaxy10, Food101, CIFAR, Flowers102, dll (10+) |
| Scale | Up to 1.8B ViT-g |
| Loss | $(1-\lambda) \mathcal{L}_{\text{pred}} + \lambda \cdot \text{SIGReg}$ |
| SIGReg test | Epps-Pulley (characteristic function, Fourier) |
| Hyperparameters | $\lambda = 0.05$ default; $V_g=2$, $V_l=8$, batch $\geq 128$, $|\mathbb{A}| = 1024$ slices, 17 integration points |
| Implementation | ~50 lines PyTorch, DDP-friendly |
| Complexity | $O(N)$ time + memory |

## Performance headline

| Setup | Metric | Score |
|---|---|---|
| ImageNet-1K linear probe | ViT-H/14 | **79%** |
| Galaxy10 in-domain 1-shot | ConvNeXtV2-Nano | **29.42** (vs DINOv2 21.05, DINOv3 24.71) |
| Galaxy10 in-domain full | ConvNeXtV2-Nano | **82.72** (vs DINOv2 78.34, DINOv3 81.60) |
| INet10 frozen probe (50 architectures <20M) | Top-1 | **91.5-95%** konsisten |
| Training loss vs downstream acc | Spearman ρ | **0.94-0.99** (first practical label-free SSL model selection) |

## Theoretical guarantees

- **Theorem 1 (LeJEPA paper)**: Isotropic Gaussian = unique optimal embedding distribution minimizing worst-case downstream prediction risk. Proved for linear probe + k-NN + kernel methods.
- **Theorem 2**: Sufficiency of directional tests — Cramér-Wold + hypersphere directions.
- **Theorem 4**: Epps-Pulley has bounded gradient/curvature (stable).
- **Theorem 5**: SIGReg bound decays $|\mathbb{A}|^{-2\alpha/(K-1)}$ — defeats curse of dimensionality when density is Sobolev-smooth.

## Signifikansi

- Recipe JEPA paling **clean, simple, provable** sampai saat ini.
- **Removes all heuristics** yang selama ini dianggap necessary di BYOL/DINO/I-JEPA family.
- **In-domain beat transfer** menantang paradigma "pretrain general, transfer everywhere" — implikasi besar untuk kita (1 researcher 1 GPU): fokus in-domain bisa beat big lab transfer.
- **Training loss predictive of downstream** = metric bawaan untuk autoresearch-style loop (no labeled val set needed).

## Batasan

- **Validated hanya di vision** (60+ arsitektur, 10+ dataset, tapi semua image).
- **Embedding di Euclidean**; iso-Gaussian tidak natural untuk hypersphere (text normalization).
- **Discrete data (text tokens) handling** belum dibahas.
- **Flat, no hierarchy**.
- **No latent variable $z$ probabilistic**.

## Hubungan ke paper lain

- **Successor ke**: I-JEPA (2023) + VICReg (2021) + Barlow Twins.
- **Precursor ke**: [LeWM](../sources/lewm.md) (Mar 2026) — apply SIGReg ke world model + action-conditioned predictor.
- **Parallel ke**: [LLM-JEPA](../sources/llm-jepa.md) — JEPA untuk LLM tapi tidak pakai SIGReg (parasit ke NTP).

## Lihat juga

- [LeJEPA paper](../sources/lejepa.md)
- [Gaussian Regularization](../concepts/gaussian-regularization.md)
- [Collapse](../concepts/collapse.md)
- [JEPA](../concepts/jepa.md)
- [Randall Balestriero](randall-balestriero.md)
- [Yann LeCun](yann-lecun.md)
