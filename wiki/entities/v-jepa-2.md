---
type: entity
created: 2026-04-23
updated: 2026-04-23
sources: [v-jepa-2]
tags: [model, jepa, video, world-model, robotics]
---

# V-JEPA 2

Video Joint-Embedding Predictive Architecture, generasi kedua. Pretrained self-supervised pada 1M+ jam video dan 1M gambar. Dua varian:
- **V-JEPA 2** (encoder, action-free): untuk understanding, prediction, video QA.
- **V-JEPA 2-AC** (encoder + action-conditioned predictor): untuk robot planning zero-shot.

## Arsitektur & Parameter

| Variant | Encoder | Predictor | Resolusi | Frames |
|---|---|---|---|---|
| V-JEPA 2 ViT-L | 300M | 22M (ViT-s) | 256/384 | 16/64 |
| V-JEPA 2 ViT-H | 600M | 22M | 256/384 | 16/64 |
| V-JEPA 2 ViT-g | 1B | 22M | 256 | 16/64 |
| V-JEPA 2 ViT-g384 | 1B | 22M | 384 | 64 |
| V-JEPA 2-AC (post-train) | 1B (frozen) | 300M (24-layer transformer) | 256 | 16 @ 4fps |

- Patch: 2×16×16 tubelet (T×H×W).
- 3D-RoPE positional embedding.
- Objective: mask-denoising L1 di representation space, stop-gradient target, EMA teacher.

## Dataset

**Pretraining (VideoMix22M / VM22M)** — 22M sampel, mix SSv2 + Kinetics 400/600/700 + HowTo100M + YT-Temporal-1B (curated via cluster retrieval) + ImageNet. >1M jam. **Tanpa supervisi bahasa.**

**Post-training (V-JEPA 2-AC)** — Droid (Khazatsky et al. 2024): ~62 jam Franka Panda teleoperated, 23K trajectory, exo camera.

## Compute & Training

- **Warmup-constant-decay** schedule (bukan cosine) — memungkinkan restart cooldown dari checkpoint sama.
- **Progressive resolution**: warmup+konstan di 16-fr 256², cooldown scale ke 64-fr 384². **8.4× reduction GPU time** vs train full-res from scratch.
- 228K steps konstan + 12K cooldown = 240K+ total.
- V-JEPA 2-AC: autoregressive teacher-forcing L1 + 2-step rollout L1.

## Metrics kunci

| Task | Metric | Value |
|---|---|---|
| SSv2 (motion) | top-1 frozen probe | **77.3** |
| Epic-Kitchens-100 anticipation | action recall@5 | **39.7** |
| PerceptionTest | SFT acc (+ Llama 3.1 8B) | **84.0** |
| TempCompass | multi-choice | **76.9** |
| Avg 6 understanding tasks | avg | **88.2** |
| Franka pick-&-place (cup, zero-shot) | success | **80%** |
| Planning time/action | wall clock | **16s** (RTX 4090) |

## Rilis

- Code: https://github.com/facebookresearch/vjepa2
- Blog: https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks
- Paper: arXiv:2506.09985

## Predecessor & Successor

- Predecessors: [I-JEPA](i-jepa.md) (2023), V-JEPA v1 (2024).
- Architectural siblings: DINO-WM (frozen DINOv2 + predictor, Zhou/LeCun/Pinto 2024).

## Lihat juga

- [V-JEPA 2 paper](../sources/v-jepa-2.md)
- [JEPA](../concepts/jepa.md)
- [Action-Conditioned JEPA](../concepts/action-conditioned-jepa.md)
- [Latent Planning](../concepts/latent-planning.md)
- [Meta FAIR](meta-fair.md)
