---
type: concept
created: 2026-04-23
updated: 2026-04-23
sources: [lewm]
tags: [jepa, end-to-end, training-dynamics, no-hack, stable-training]
---

# End-to-End JEPA

## Ringkasan

**End-to-end JEPA** = training [JEPA](jepa.md) dengan **gradien penuh mengalir ke seluruh parameter (encoder + predictor + regularizer)** dari raw input (pixel/token), **tanpa heuristik stabilisasi** seperti stop-gradient, exponential moving average (EMA) target, atau frozen pretrained encoder.

Ini adalah arah yang **sulit** sejak JEPA diformulasikan (LeCun 2022). Praktek mainstream JEPA era I-JEPA / V-JEPA memakai **EMA + stop-gradient** untuk stabilisasi. Alternatif lain (DINO-WM) memakai **frozen foundation encoder**. Satu-satunya end-to-end alternative sebelum LeWM adalah **PLDM** (Sobal et al. 2022) dengan VICReg 7-term loss — fragile dan butuh tuning ekstensif.

[LeWM](../sources/lewm.md) (Maes et al., Mar 2026) adalah **JEPA pertama yang end-to-end, stabil, dan simple** sekaligus. Kuncinya: [SIGReg](gaussian-regularization.md) — Gaussian distribution-matching regularizer yang provable anti-collapse.

## Mengapa end-to-end penting (argumen LeWM)

### 1. Bukan terikat ke pretraining domain

Frozen encoder (DINO-WM) dibatasi oleh domain pretraining encoder (DINOv2 dilatih di ~124M natural images). Untuk domain dengan shift distribusi (robotics simulation, synthetic data), encoder frozen bisa miss task-relevant features.

End-to-end memungkinkan encoder **beradaptasi ke domain target** — latent space spesifik ke task environment.

### 2. Simplicity & reproducibility

Stop-gradient + EMA + auxiliary supervision butuh:
- EMA rate tuning.
- Target network schedule.
- Auxiliary loss weighting.
- Architectural asymmetry (predictor on one branch).

Setiap elemen adalah hyperparameter tambahan. End-to-end JEPA minimal (encoder + predictor + 2-term loss) punya:
- **1 hyperparameter** ($\lambda$).
- **Logarithmic hyperparameter search** (bisection).
- Trainable di single GPU dalam jam-jam, bukan hari.

### 3. Teoretical cleanliness

Stop-gradient dan EMA adalah **tricks** — dual perspectives paper (Ponce et al. 2026) menyebut pemahaman teoretisnya "limited, tidak correspond ke well-defined objective minimization". 

End-to-end dengan regularizer yang provable (SIGReg + Cramér–Wold) memberikan:
- **Well-defined loss** yang benar-benar di-minimize.
- **Gradients well-behaved** (tidak ada stale target).
- **Jaminan anti-collapse** analitik.

### 4. Parameter efficiency

Paper LeWM: 15M parameter (ViT-Tiny encoder + small predictor). Foundation-model-based WM (DINO-WM) pakai DINOv2 ~86M params minimum. End-to-end **compact model spesifik ke task** > **huge frozen general model**.

## Mengapa end-to-end sulit

### Collapse sebagai magnet utama

Tanpa stabilization:
- Prediction loss $\| \hat{z}_{t+1} - z_{t+1} \|^2$ punya **trivial optimum**: encoder map semua input ke konstanta $c$, predictor output $c$, loss = 0.
- Gradien alami mengalirkan parameter ke direction ini.

Heuristic stabilization (EMA/SG) **memecah symmetry** yang menyebabkan collapse. Tanpa itu, regularizer harus cukup kuat untuk lawan tarikan collapse.

### Multi-term regularizer fragile

VICReg / PLDM solution: banyak term (variance, covariance, time-variance, time-covariance, time-similarity, invariance, IDM). Problem:
- 6+ koefisien → grid search $O(n^6)$ infeasible.
- Term bisa saling mengganggu (variance push spread, covariance push decorrelate, time-var push temporal smoothness → gradien competing).
- Fragile across environments → perlu per-environment tuning.

### Prior work yang gagal/limited

| Method | End-to-end? | Problem |
|---|---|---|
| BYOL, SimSiam | Tidak (stop-grad) | Perlu asymmetry trick |
| DINO, MoCo | Tidak (EMA target) | Stale target, EMA rate tuning |
| I-JEPA, V-JEPA | Tidak (EMA + SG) | Idem |
| DINO-WM | Tidak (frozen) | Bounded by pretraining |
| **PLDM (Sobal 2022)** | **Ya** | **7-term loss, fragile, 6 hyperparameter** |
| **LeWM (Maes 2026)** | **Ya** | **2-term, 1 hyperparameter, provable, stable** |

## Resep LeWM (referensi)

```
enc = ViT-Tiny (5M params) + projection (1-layer MLP + BatchNorm)
pred = 6-layer transformer (10M params) + action via AdaLN

loss = MSE(pred(z_t, a_t), z_{t+1}) + 0.1 * SIGReg(Z)

SIGReg(Z):
    for m in 1..1024:
        u_m ~ Uniform(sphere)
        h_m = Z @ u_m
        T_m = Epps-Pulley_test(h_m, target=N(0,1))
    return mean(T_m)

training: Adam, single GPU, jam-an
```

## Implikasi untuk desain riset

1. **Baseline minimal untuk eksperimen JEPA**: LeWM adalah baseline "simplest thing that works". Kalau modifikasi arsitektur atau loss, test against LeWM as floor.

2. **Debugging pipeline**: karena 1 hyperparameter, isolating failure mode lebih mudah. Kalau gagal, bukan karena $\lambda$ off — sesuatu yang lebih fundamental.

3. **Template untuk modality lain**: skeleton `enc + pred + pred_loss + dist_regularizer` bisa diangkat ke text, graph, audio. Yang diganti: encoder arch + target distribution + (mungkin) distance test.

4. **Research frontier pergeseran**: focus pindah dari "bagaimana stabilkan JEPA" (solved by LeWM) ke "**apa target distribution yang tepat**", "**bagaimana hierarchical**", "**bagaimana multimodality via latent $z$**".

## Pertanyaan terbuka

- **Apakah SIGReg cukup di scale yang lebih besar** (encoder 1B parameter, data 100M video)?
- **Bisakah end-to-end JEPA dikombinasi dengan latent $z$** untuk multimodality? LeWM tidak memakainya.
- **End-to-end H-JEPA**: apakah 2-term loss cukup di semua level hierarki?
- **Non-action setting**: LeWM masih perlu action label. Bisakah end-to-end JEPA tanpa action (purely observational)?

## Lihat juga

- [JEPA](jepa.md) — arsitektur.
- [Representation Collapse](collapse.md) — masalah yang dihindari.
- [Gaussian Regularization (SIGReg)](gaussian-regularization.md) — kuncinya.
- [VICReg](vicreg.md) — predecessor approach.
- [LeWM](../sources/lewm.md) — realization konkret.
