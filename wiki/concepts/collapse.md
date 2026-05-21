---
type: concept
created: 2026-04-23
updated: 2026-04-23
sources: [lecun-2022-path-ami, lewm]
tags: [collapse, ssl, ebm, failure-mode]
---

# Representation Collapse

## Ringkasan

**Collapse** = failure mode di SSL/EBM di mana model "cheat": energy function jadi flat/konstan, atau representasi jadi uninformative. Model look trained, tapi belajar nothing useful.

Ini adalah **masalah sentral** yang kebanyakan arsitektur SSL modern harus design around-nya.

## Taksonomi collapse (LeCun 2022, Figure 10)

Empat arsitektur SSL canonical, masing-masing dengan profil collapse yang berbeda:

### (a) Deterministic predictive / regression
```
x → Enc → s_x → Pred → ỹ → D(y, ỹ)
```
**Tidak bisa collapse** — satu $x$ maps ke satu $\tilde{y}$, dan loss memaksa $\tilde{y} = y$. Tapi: tidak bisa represent multi-modal $y$.

### (b) Generative latent-variable
```
(x, z) → Pred → ỹ → D(y, ỹ)
```
**Bisa collapse** jika $z$ terlalu high-capacity. Contoh: jika $\dim(z) \geq \dim(y)$, predictor bisa learn to ignore $x$ dan copy $z$ ke $y$. Energy flat = nol di mana-mana.

Solusi: **regularize $z$** (diskritisasi/sparsify/noise).

### (c) Auto-encoder
```
y → Enc → s_y → Dec → ỹ → D(y, ỹ)
```
**Bisa collapse** jika $s_y$ punya cukup info capacity untuk jadi identitas. Rekonstruksi = identity, $s_y$ = $y$, representasi useless.

Solusi: bottleneck ($\dim s_y < \dim y$), noise injection (DAE), sparsity.

### (d) Joint Embedding (termasuk JEPA)
```
x → Enc_x → s_x ─┐
                 ├→ D
y → Enc_y → s_y ─┘
```
**Bisa collapse** jika encoder output konstan: $s_x = s_y = c$. Semua $(x,y)$ dapat energy nol. Ini adalah mode collapse paling berbahaya karena loss bisa turun cepat ke nol.

Solusi: **kriteria informativeness** — $s_x$ harus carry info tentang $x$, idem $s_y$. Lihat [VICReg](vicreg.md).

## Dua pendekatan mencegah collapse

### Contrastive methods
Inject "negative" sampel $\hat{y}$ dan paksa $F(x, \hat{y}) > F(x, y)$. Kalau encoder collapse (output konstan), $F$ jadi sama untuk semua pair → loss kontrastif high. Loss memaksa encoder diversify.

**Problem**: curse of dimensionality. Di dim tinggi, butuh exponentially many negatives.

### Regularized (non-contrastive) methods
Tidak pakai negatives. Tambah regularizer yang directly measure "informativeness" atau "volume low-energy":
- Max info $s_x$ tentang $x$ (variance preservation, decorrelation).
- Min info $z$.
- Regularize volume ruang yang bisa di-reconstruct.

Metode konkrit: [VICReg](vicreg.md), Barlow Twins, sparse coding, VAE.

### Hybrid: teknik-teknik "heuristic"
Praktek empiris mainstream JEPA (sebelum LeWM) pakai kombinasi:
- **Stop-gradient** (BYOL, SimSiam) — satu branch di-stop-grad supaya asimetri break symmetry.
- **EMA target encoder** (DINO, MoCo) — target encoder adalah EMA dari online encoder, lebih stabil.
- **Frozen pretrained encoder** (DINO-WM) — pakai encoder eksternal, tidak di-train.

LeCun menyebut ini "hacky" — [LeWM](../sources/lewm.md) (2026) pisahkan diri: **no stop-grad, no EMA, no frozen encoder**. Lihat section "Solusi LeWM" di bawah.

## Solusi LeWM — distribution matching via SIGReg

LeWM (Maes, Le Lidec, Scieur, LeCun, Balestriero 2026) adalah JEPA pertama yang dilatih **end-to-end dari pixel** tanpa heuristik anti-collapse. Kontribusi inti: regularizer bernama **SIGReg** (Sketched Isotropic Gaussian Regularizer) yang mendorong distribusi embedding ke $\mathcal{N}(0, \boldsymbol{I})$ **isotropic Gaussian**.

### Formulasi

Alih-alih regularize per-dimensi (VICReg: variance hinge + covariance off-diagonal → 0), SIGReg regularize **distribusi penuh**:

1. Proyeksikan tensor embedding $\boldsymbol{Z} \in \mathbb{R}^{N \times B \times d}$ ke $M$ arah random unit-norm $\boldsymbol{u}^{(m)} \in \mathbb{S}^{d-1}$, menghasilkan $M$ proyeksi 1D.
2. Hitung Epps–Pulley univariate normality test statistic $T^{(m)}$ di tiap proyeksi (mengukur jarak empirical characteristic function ke $\phi_0(t) = e^{-t^2/2}$).
3. SIGReg = rata-rata $T^{(m)}$ across projections.

**Jaminan via Cramér–Wold theorem**: 
$$\text{SIGReg}(\boldsymbol{Z}) \to 0 \iff \mathbb{P}_{\boldsymbol{Z}} \to \mathcal{N}(0, \boldsymbol{I})$$

Matching semua 1D marginals ≡ matching full joint distribution. Ini yang dimaksud paper sebagai **provable anti-collapse**.

**Loss total LeWM** cuma 2 term:
$$\mathcal{L}_{\text{LeWM}} = \mathcal{L}_{\text{pred}} + \lambda \cdot \text{SIGReg}(\boldsymbol{Z})$$

$\lambda = 0.1$ default, robust di $[0.01, 0.2]$. Hanya **1 hyperparameter tunable** (vs 6 di PLDM/VICReg).

### Kenapa ini elegan

- **Tidak asimetri**: symmetric encoder, no stop-grad, no EMA.
- **Provable**: Cramér–Wold memberikan asymptotic guarantee, bukan empirical heuristic.
- **Scalable**: random projection sketch menghindari curse-of-dimensionality di density estimation high-dim.
- **Encoder-agnostic**: ablation paper menunjukkan ViT dan ResNet-18 sama bekerja.

### Kenapa ini masih belum "final"

Isotropic Gaussian adalah asumsi target distribution yang **convenient tapi tidak netral**:
- Environment low intrinsic dimensionality (e.g., TwoRoom di eksperimen LeWM) **underperform** — memaksa high-dim Gaussian pada manifold berdimensi rendah merusak struktur.
- Gaussian = unimodal, symmetric, thin-tail. Dinamika multimodal (kontak, bifurkasi) tidak kompatibel.
- SIGReg di-apply **step-wise**, bukan trajectory-wise. Structure dependence temporal tidak di-enforce.

Jadi LeWM memecahkan collapse "hackiness pipeline" tapi mungkin memperkenalkan **asumsi baru** (Gaussian-at-marginal) yang sendirinya bisa di-question. Lihat [gaussian-regularization](gaussian-regularization.md) untuk diskusi lanjut.

## Informational collapse vs dimensional collapse

Dua varian:
- **Informational collapse**: $s$ kehilangan info tentang input. Bisa terjadi bahkan jika $s$ tidak konstan (misal projektifkan ke subspace kecil).
- **Dimensional collapse**: komponen-komponen $s$ jadi redundant (covariance rank-deficient). VICReg specifically tackles this via covariance loss.

## Collapse vs underfitting

Penting dibedakan:
- **Underfitting** = model tidak punya kapasitas untuk memodelkan data. Loss tinggi.
- **Collapse** = model menemukan solusi trivial yang minimize loss tapi tidak useful. Loss rendah tapi representasi tidak informative.

Collapse = *pathological minimum* dari objective.

## Bagaimana cek collapse?

Sinyal empiris:
1. **Rank** dari matriks representasi batch (rendah = dimensional collapse).
2. **Varians** per-dimension (konstan = informational collapse).
3. **Mutual information** antara input dan representasi (rendah = collapse).
4. **Downstream task performance** (linear probe) — collapse biasanya tampak di sini.

## Relevansi untuk riset kita

Collapse adalah salah satu titik serang paling menarik:
- **LeWM** (2026) claim solusi end-to-end tanpa hack — valid? Robust? Di domain apa?
- **Teori collapse yang tight** — apakah ada framework informasi-teoretik yang memprediksi kapan arsitektur collapse, bukan cuma eksperimen trial-and-error?
- **Collapse di modality non-visual** (text, graf, audio) — apakah mekanisme sama?

## Lihat juga

- [Energy-Based Models](energy-based-models.md)
- [JEPA](jepa.md)
- [VICReg](vicreg.md)
- [LeCun 2022 AMI](../sources/lecun-2022-path-ami.md) — Figure 10 & Section 4.3.
