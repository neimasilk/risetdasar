---
type: concept
created: 2026-04-23
updated: 2026-04-23
sources: [lecun-2022-path-ami]
tags: [vicreg, non-contrastive, jepa-training]
---

# VICReg

## Ringkasan

**VICReg** (Variance-Invariance-Covariance Regularization, Bardes et al. 2021) adalah metode non-contrastive untuk training joint-embedding / JEPA architectures. Di paper LeCun 2022 dipakai sebagai instansiasi konkret yang show "how to train JEPA without contrastive samples."

Ide inti: daripada pakai negatives (contrastive), pakai **regularizer di komponen-komponen embedding** — paksa representasi punya informativeness tinggi di dimensi-dimensi berbeda.

## Tiga kriteria VICReg

Dari encoder $s_x = Enc(x)$ dan $s_y = Enc(y)$, expand ke higher-dim embedding $v_x, v_y$ via MLP expander. Loss = kombinasi:

### 1. Variance (V)
Hinge loss pada standard deviation tiap komponen $v$:
$$L_V = \frac{1}{d} \sum_{j=1}^d \max(0, \gamma - \text{std}(v_j))$$

Paksa setiap komponen punya varians ≥ threshold. Cegah encoder collapse ke constant.

### 2. Invariance (I)
L2 distance antara $v_x$ dan $v_y$ (atau prediksi predictor):
$$L_I = \|v_x - v_y\|^2$$

Ini adalah prediction loss standard — $s_y$ predictable dari $s_x$.

### 3. Covariance (C)
Covariance matrix of $v$ over batch → off-diagonal didorong ke nol:
$$L_C = \frac{1}{d} \sum_{i \neq j} [\text{Cov}(v)]_{ij}^2$$

Paksa komponen-komponen jadi decorrelated → setiap dim carry info independent.

## Loss total
$$L = \lambda L_I + \mu (L_V^x + L_V^y) + \nu (L_C^x + L_C^y)$$

## Kenapa ini bekerja (non-contrastive)

- **Variance** cegah informational collapse (output konstan).
- **Covariance** cegah dimensional collapse (dim redundant).
- **Invariance** = supervision signal.

Kriteria 1 dan 3 maximise info content tanpa perlu sampling contrastive pairs. LeCun frames ini sebagai "**dimension-contrastive** vs sample-contrastive" — kita push berbeda-beda di dimensi embedding, bukan di sampel.

## Expander module

Penting — variance + covariance losses dihitung setelah $s$ di-map lewat non-linear MLP "expander" ke space yang lebih tinggi. Alasan: expander menyediakan ruang di mana decorrelation bisa dipaksakan tanpa destroy $s$ yang sudah informative.

## VICReg vs alternatives

- **BYOL/SimSiam** — pakai stop-gradient + predictor asymmetry. Effective empirically tapi teorinya less clear.
- **Barlow Twins** — sama ide (cross-correlation ke identity matrix), slight variant.
- **DINO/MoCo** — pakai EMA target encoder, more contrastive-ish.
- **VICReg** — fully symmetric, no stop-grad needed, theoretically clean.

## Keterbatasan

- **Depends on batch size** — covariance estimate butuh batch cukup besar.
- **Hyperparameter tuning** — ratio $\lambda, \mu, \nu$ butuh tuning.
- **Expander dimension** — non-trivial to pick.

## Relevansi

Di paper LeCun 2022, VICReg disajikan sebagai "bukti konsep" bahwa non-contrastive training JEPA feasible. Tapi ini hanya satu dari banyak solusi possible. LeWM (2026) mengambil arah lain — Gaussian regularization + single loss term.

## Lihat juga

- [JEPA](jepa.md)
- [Representation Collapse](collapse.md)
- [Energy-Based Models](energy-based-models.md)
- [LeCun 2022 AMI](../sources/lecun-2022-path-ami.md) — Section 4.5
