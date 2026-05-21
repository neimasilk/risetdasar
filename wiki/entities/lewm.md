---
type: entity
created: 2026-04-23
updated: 2026-04-23
sources: [lewm]
tags: [model, jepa, world-model, end-to-end]
---

# LeWM — LeWorldModel

## Apa itu

**LeWM** (LeWorldModel) adalah model Joint-Embedding Predictive Architecture (JEPA) world-model yang diperkenalkan oleh Maes, Le Lidec, Scieur, LeCun, Balestriero (Mar 2026). Claim utama: **JEPA pertama yang dilatih stabil end-to-end dari raw pixel tanpa stop-gradient, EMA, atau frozen pretrained encoder**.

## Taglines

- "The first JEPA that trains stably end-to-end from raw pixels using only two loss terms."
- "Reduces tunable loss hyperparameters from six to one compared to the only existing end-to-end alternative."
- "15M parameters, trainable on a single GPU in a few hours, plans up to 48× faster than foundation-model-based world models."

## Spesifikasi teknis

### Arsitektur
- **Encoder**: ViT-Tiny (5M params). Patch 14, 12 layers, 3 heads, hidden 192. `[CLS]` token output + projection (1-layer MLP + BatchNorm).
- **Predictor**: 6-layer transformer (10M params), 16 heads, 10% dropout. Action via AdaLN (Adaptive Layer Normalization, init zero).
- **Total**: ~15M parameter.

### Training
- **Loss**: $\mathcal{L}_{\text{LeWM}} = \mathcal{L}_{\text{pred}} + \lambda \cdot \text{SIGReg}(\boldsymbol{Z})$ dengan $\lambda = 0.1$.
- **Prediction loss**: MSE di latent space, teacher forcing.
- **SIGReg**: $M = 1024$ random projections, Epps-Pulley univariate normality test, Cramér-Wold guarantee.
- **Optimizer**: PyTorch standard (Adam-like).
- **Hardware**: single NVIDIA L40S GPU.
- **Framework**: `stable-worldmodel` + `stable-pretraining` (Balestriero et al.).
- **Frame skip**: 5. Batch 128, sub-trajectory 4 frame + 4 action block.
- **Resolution**: 224×224 pixel.

### Inference (Planning)
- **Cross-Entropy Method (CEM)** di action space.
- 300 candidate × 30 iterations (Push-T) / 10 iterations (others).
- Horizon $H = 5$ frame-block (= 25 env step dengan frame-skip 5).
- **Model Predictive Control** receding-horizon.

## Klaim performa

| Task | LeWM | DINO-WM | PLDM |
|---|---|---|---|
| Push-T success rate | ~90% | ~10% | ~72% |
| OGBench-Cube (fixed FLOPs) | ~78% | ~48% | — |
| TwoRoom | lebih rendah | lebih tinggi | lebih tinggi |
| Reacher | kompetitif | — | — |
| Full planning time | ~0.98s | ~47s | — |

**Speedup planning**: 48× lebih cepat dari DINO-WM di full planning (pixel-only setting).

## Penulis & afiliasi

- **Lucas Maes** (equal contribution)* — Mila & Université de Montréal. Correspondence: `lucas.maes@mila.quebec`. Juga co-author `stable-worldmodel` dan `stable-pretraining` framework.
- **Quentin Le Lidec** (equal contribution)* — New York University.
- **Damien Scieur** — Mila & Samsung SAIL.
- **Yann LeCun** — NYU (lihat [yann-lecun](yann-lecun.md)).
- **Randall Balestriero** — Brown University. Prolific theoretician, co-author SIGReg (LeJEPA, 2025) dan "Contrastive and non-contrastive SSL recover global and local spectral embedding methods" (NeurIPS 2022).

## Posisi dalam keluarga JEPA

```
LeCun 2022 (theoretical blueprint)
    ├── I-JEPA (Assran 2023) — image, EMA + SG
    ├── V-JEPA (2023) / V-JEPA 2 (2025) — video, EMA + SG
    ├── PLDM (Sobal 2022) — end-to-end, VICReg 7-term, fragile
    ├── DINO-WM (Zhou 2025) — frozen DINOv2, not end-to-end
    └── LeWM (Maes 2026) — end-to-end, SIGReg 2-term, stable ← SOTA simple
        ├── LeJEPA (Balestriero, LeCun 2025) — originator SIGReg
        └── Causal-JEPA (Nam, Le Lidec, Maes, LeCun, Balestriero 2026)
```

## Artefak

- **Paper**: arXiv:2603.19312, 13 Mar 2026.
- **Website & Code**: ditautkan dari abstract paper (URL links in PDF).
- **Framework**: `stable-worldmodel` (Maes et al. 2026) dan `stable-pretraining` (Balestriero et al. 2025) — reproducible research tooling.

## Kritik (rangkum; detail di [source page](../sources/lewm.md))

- Gaussian prior mismatch di low-intrinsic-dim environment (TwoRoom).
- Tidak ada latent $z$ JEPA klasik → deterministic predictor, tidak address multimodality.
- Short-horizon only.
- Butuh action label.

## Relevansi untuk riset kita

- **Baseline reproducible**: 15M params @ single GPU — viable untuk eksperimen kita.
- **Template 2-term loss**: adoptable ke modality lain.
- **Critique target**: Gaussian assumption, step-wise (vs trajectory), short-horizon — titik serang paper masa depan.

## Lihat juga

- [LeWM source page](../sources/lewm.md)
- [JEPA](../concepts/jepa.md)
- [End-to-End JEPA](../concepts/end-to-end-jepa.md)
- [Gaussian Regularization](../concepts/gaussian-regularization.md)
- [Representation Collapse](../concepts/collapse.md)
- [Yann LeCun](yann-lecun.md)
- [Randall Balestriero](randall-balestriero.md)
