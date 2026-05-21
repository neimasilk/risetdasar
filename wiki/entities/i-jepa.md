---
type: entity
created: 2026-04-23
updated: 2026-04-23
sources: [i-jepa]
tags: [model, jepa, vision]
---

# I-JEPA (Image-based Joint-Embedding Predictive Architecture)

## Model card

| Aspect | Value |
|---|---|
| Paper | Assran et al., CVPR 2023, arXiv:2301.08243 |
| Pretraining dataset | ImageNet-1K (default), ImageNet-22K (scaling) |
| Architectures | ViT-B/16, ViT-L/16, ViT-H/14, ViT-H/16, ViT-H/16 @ 448, ViT-G/16 |
| Predictor | Narrow ViT, embed dim 384, depth 6-16 |
| Target encoder | EMA dari context encoder, momentum 0.996 → 1.0 |
| Loss | Average L2 di patch-level representation space |
| Augmentation | Minimal (horizontal flip + random resized crop) |
| Batch size | 2048 |
| Optimizer | AdamW, cosine LR schedule |
| Hardware headline | ViT-H/14 di 16 A100, < 72 jam |
| Code | facebookresearch/ijepa (GitHub, public) |

## Downstream performance (headline)

| Benchmark | Arch | Score |
|---|---|---|
| ImageNet-1K linear probe | ViT-H/16 @ 448, 300ep | **81.1** |
| ImageNet-1K linear probe | ViT-H/14, 300ep | 79.3 |
| ImageNet-1% semi-supervised | ViT-H/16 @ 448 | 77.3 |
| ImageNet-1K full fine-tuning | ViT-H/16 @ 448 | 87.1 |
| CIFAR100 linear probe | ViT-H/14 | 87.5 |
| Clevr/Dist (depth) | ViT-H/14 | 72.4 |

## Signifikansi

- **Instansiasi konkret pertama** kerangka [JEPA](../concepts/jepa.md) (LeCun 2022) untuk citra.
- Demonstrasi bahwa prediction-in-embedding tanpa view augmentation bisa kompetitif dengan invariance-based methods.
- **Benchmark reference** untuk JEPA-family selanjutnya (V-JEPA 2024, V-JEPA 2 2025, MC-JEPA, LeWM 2026).

## Lihat juga

- [I-JEPA paper](../sources/i-jepa.md)
- [JEPA](../concepts/jepa.md)
- [Mahmoud Assran](mahmoud-assran.md) (lead)
- [Yann LeCun](yann-lecun.md) (co-author)
