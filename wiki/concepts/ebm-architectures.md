---
type: concept
created: 2026-04-23
updated: 2026-04-23
sources: [ebm-tutorial-lecun-2006, lecun-2022-path-ami]
tags: [ebm, architecture, theory]
---

# Taksonomi Arsitektur EBM

Arsitektur canonical yang diformulasikan [LeCun et al. 2006 tutorial](../sources/ebm-tutorial-lecun-2006.md). Berguna untuk klasifikasi arsitektur SSL/JEPA modern sebagai instansi canonical.

## 1. Regressor

$$E(W, Y, X) = \|Y - G_W(X)\|^2$$

Inference: $Y^* = G_W(X)$. Energy loss cukup — quadratic menjamin pull-up implicit sekeliling minimum. **Auto-contrastive arsitektur.**

## 2. Binary classifier

$$E(W, Y, X) = -Y \cdot G_W(X), \quad Y \in \{-1, +1\}$$

Inference: $Y^* = \text{sign}(G_W(X))$. Hinge → perceptron/SVM. Log loss → logistic regression.

## 3. Multiclass classifier

$$E(W, Y, X) = \sum_k \delta(Y - k) g_k, \quad G_W(X) = (g_0, \ldots, g_{K-1})$$

Inference: argmax output. NLL → softmax cross-entropy (workhorse modern classification).

## 4. Implicit regression / Siamese

(Bromley 1993; Chopra 2005 face verif; Hadsell 2006 DrLIM)

$$E(W, Y_1, Y_2) = \|G_W(Y_1) - G_W(Y_2)\|$$

Dua encoder **shared weights**; energy = distance di embedding space. **Tidak auto-contrastive** — butuh loss dengan pull-up atau regularizer.

**→ Leluhur langsung JEPA joint-embedding.** Semua SSL encoder-based (SimCLR, MoCo, BYOL, DINO, VICReg, I-JEPA, V-JEPA) = turunan arsitektur 4 dengan loss dan augmentasi berbeda.

## 5. LV-EBM (latent variable)

$$F_W(Y, X) = \min_{Z \in \mathcal{Z}} E(W, Z, Y, X)$$

Atau free-energy $F_W = -\frac{1}{\beta}\log\int e^{-\beta E(W,Z,Y,X)} dZ$.

$Z$ parametrize **multi-modality** yang tidak bisa dideduce dari $X$. Butuh regularisasi $Z$.

**→ Leluhur langsung latent-augmented JEPA.** LeCun 2022 JEPA dengan $z$ = arsitektur 4 + 5 fused.

## 6. Factor graph EBM / structured prediction

$$E(W, Y, X) = \sum_{c \in \text{factors}} E_c(W, Y_c, X_c)$$

Inference via belief propagation / sum-product / min-sum / Viterbi. **Menyatukan:** CRF (Lafferty 2001), max-margin Markov (Taskar 2003), HMM-NN hybrids, CTC, structured sequence labeling, Graph Transformer Networks.

## 7. Graph Transformer Networks (GTN)

Trellis-based hierarchical sequence modeling dengan global training via backprop through dynamic programming. **Relasi konseptual ke H-JEPA**: hierarchical structured prediction dengan joint training.

## Ringkasan: arsitektur → collapse risk → loss requirement

| Arsitektur | Collapse risk | Loss requirement |
|---|---|---|
| 1. Regressor | None (auto-contrastive) | Energy loss OK |
| 2. Binary classifier | Low | Hinge / log OK |
| 3. Multiclass | Low | NLL (softmax) OK |
| 4. Siamese | **High** | Must pull-up (margin/contrastive/regularizer) |
| 5. LV-EBM | **High** (latent can absorb) | Must regularize Z + pull-up |
| 6. Factor graph | Medium | Depends on factors |
| 7. GTN | Medium | Global loss with pull-up |

## Hubungan dengan JEPA-family modern

- **SimCLR, MoCo, SimSiam, BYOL, DINO** = arsitektur 4 + regularisasi berbeda.
- **JEPA (LeCun 2022)** = arsitektur 4 + 5 hybrid.
- **VICReg, Barlow Twins** = arsitektur 4 + **variance/covariance regularizer** — kategori baru melampaui taksonomi 2006.
- **I-JEPA, V-JEPA, LeWM** = arsitektur 4+5 dengan instansi berbeda untuk image/video.

## Pertanyaan terbuka

- Arsitektur 5 (LV-EBM) dengan $Z$ diskrit/kategorikal — cocok untuk text prediction?
- Arsitektur 6 (factor graph EBM) jarang dipakai di SSL modern. Ruang untuk factor-graph JEPA?
- Arsitektur 7 (GTN) = "structured hierarchical" — relasi formal dengan H-JEPA?

## Lihat juga

- [EBM Tutorial 2006](../sources/ebm-tutorial-lecun-2006.md) — Section 3, 4, 6, 7
- [JEPA](jepa.md), [Hierarchical JEPA](hierarchical-jepa.md)
- [Energy-Based Models](energy-based-models.md)
