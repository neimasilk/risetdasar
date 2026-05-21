---
type: concept
created: 2026-04-23
updated: 2026-04-23
sources: [ebm-tutorial-lecun-2006, lecun-2022-path-ami]
tags: [ebm, loss-function, theory, training]
---

# Loss Function Taxonomy untuk Energy-Based Learning

Taksonomi loss function dari [LeCun et al. 2006 tutorial](../sources/ebm-tutorial-lecun-2006.md). **Checklist** saat desain loss baru untuk SSL/JEPA.

## Struktur umum

Per-sample loss $L(W, Y^i, X^i)$ dengan argumen:
- $E(W, Y^i, X^i)$ — energi correct.
- $E(W, \bar{Y}^i, X^i)$ — energi **most offending incorrect** ($\bar{Y}^i = \arg\min_{Y \neq Y^i} E$).
- $m > 0$ — margin (optional).

## Energy loss (default bad)

$$L_{\text{energy}} = E(W, Y^i, X^i)$$

Hanya push-down. **Collapse-prone** kecuali arsitektur auto-contrastive (MSE regression $E = \|Y - G(X)\|^2$).

## Generalized perceptron

$$L_{\text{perc}} = E(W, Y^i, X^i) - \min_{Y} E(W, Y, X^i)$$

Always $\geq 0$. Push-down correct, pull-up model's argmin. **No margin** → gap bisa arbitrary kecil → masih risk collapse.

## Hinge (SVM, max-margin Markov)

$$L_{\text{hinge}} = \max(0, m + E_{\text{correct}} - E_{\bar{Y}})$$

Finite margin $m$. Convex. Workhorse SVM / max-margin structured.

## Log loss (soft hinge)

$$L_{\log} = \log(1 + e^{E_{\text{correct}} - E_{\bar{Y}}})$$

Infinite soft margin. Convex. Equivalent ke binary NLL kalau $|\mathcal{Y}|=2$.

## LVQ2 (Kohonen; Driancourt-Bottou 1991)

$$L_{\text{lvq2}} = \min\left(1, \max\left(0, \frac{E_{\text{correct}} - E_{\bar{Y}}}{\delta E_{\text{correct}}}\right)\right)$$

Zero-margin, **saturates** rasio. Robust outlier. Non-convex. Historis untuk discriminative speech training.

## MCE (Juang 1997)

$$L_{\text{mce}} = \sigma(E_{\text{correct}} - E_{\bar{Y}})$$

Sigmoid smoothing error count. Saturates → outlier-robust. Non-convex.

## Square-square (Chopra 2005, DrLIM 2006)

$$L_{\text{sq-sq}} = E_{\text{correct}}^2 + (\max(0, m - E_{\bar{Y}}))^2$$

Pin-down correct ke 0, pin-up incorrect di atas $m$. Butuh $E \geq 0$ (distance-based output). **Leluhur langsung loss kontrastif JEPA-era.**

## Square-exponential (LeCun-Huang 2005; Osadchy 2005)

$$L_{\text{sq-exp}} = E_{\text{correct}}^2 + \gamma e^{-E_{\bar{Y}}}$$

Infinite margin, exponential force decay. Dipakai face detection + pose. **Under-explored di SSL modern.**

## Negative Log-Likelihood (NLL / cross-entropy)

$$L_{\text{nll}} = E(W,Y^i,X^i) + \frac{1}{\beta}\log\int e^{-\beta E(W,y,X^i)} dy$$

Pull-up **semua** answer weighted oleh $P(Y|X, W)$ model. Butuh partition (bisa intractable).

Gradient:
$$\nabla_W L_{\text{nll}} = \nabla_W E_{\text{correct}} - \mathbb{E}_{Y \sim P(Y|X^i,W)}[\nabla_W E(W,Y,X^i)]$$

Aliases: cross-entropy, MMI, discriminative forward training. Limit $\beta \to \infty$ → perceptron; $|\mathcal{Y}|=2$ → log loss.

## MEE (minimum empirical error)

$$L_{\text{mee}} = 1 - P(Y^i|X^i, W)$$

Additive (vs multiplicative MLE). Saturates → outlier-robust. Non-convex.

## Tabel ringkas

| Loss | Pull-up | Margin | Partition | Convex | Robust |
|---|---|---|---|---|---|
| Energy | ✗ | - | ✗ | - | - |
| Perceptron | model's best | 0 | ✗ | ✓ | ✗ |
| Hinge | offending | finite | ✗ | ✓ | ✗ |
| Log | offending | ∞ soft | ✗ | ✓ | ✗ |
| LVQ2 | offending | 0 | ✗ | ✗ | ✓ |
| MCE | offending | 0 | ✗ | ✗ | ✓ |
| Square-square | offending | finite | ✗ | ✓ | ✗ |
| Square-exp | offending | ∞ | ✗ | ✓ | ✗ |
| NLL | all weighted | ∞ | ✓ | ✓ | ✗ |
| MEE | all weighted | - | ✓ | ✗ | ✓ |

## Hubungan ke SSL/JEPA-era

- **Contrastive SSL** (SimCLR, InfoNCE, MoCo) = varian **log loss / NLL** dengan negatives dari batch.
- **Triplet loss** (FaceNet) = **hinge** dengan explicit triplet.
- **VICReg, Barlow Twins, SIGReg** = **regularized methods** — tidak ada di tabel 2006 karena baru. Inspirasi awal: Teh et al. 2003 (sparse overcomplete).
- **BYOL, SimSiam** = energy loss + stop-gradient trick → arsitektur auto-contrastive by construction.

## Pertanyaan terbuka

- Apakah **square-exponential / LVQ2** — dilupakan di SSL-era — bisa outperform InfoNCE di noisy web-scale?
- Bagaimana **analog margin $m$** untuk JEPA non-contrastive?
- Taksonomi 2006 perlu **kolom ke-4: volume regularizer**?

## Lihat juga

- [EBM Tutorial 2006](../sources/ebm-tutorial-lecun-2006.md)
- [Energy-Based Models](energy-based-models.md)
- [Collapse](collapse.md)
