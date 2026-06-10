---
type: concept
created: 2026-04-23
updated: 2026-06-10
sources: [lewm]
tags: [regularization, gaussian, sigreg, anti-collapse, distribution-matching, cramer-wold, jepa]
---

# Gaussian Regularization (SIGReg)

## Ringkasan

**Gaussian regularization** adalah keluarga teknik yang memaksa distribusi representasi (embedding) mendekati Gaussian — biasanya isotropic $\mathcal{N}(0, \boldsymbol{I})$. Di konteks [JEPA](jepa.md) dan SSL, ini adalah alternatif "distribution-matching" terhadap regularizer per-dimensi (VICReg: variance hinge + covariance decorrelate).

Instansiasi paling mature adalah **SIGReg (Sketched Isotropic Gaussian Regularizer)** yang diperkenalkan Balestriero & LeCun 2025 (LeJEPA) dan dipakai di [LeWM](../sources/lewm.md) (2026) sebagai anti-collapse regularizer. SIGReg memberikan **provable anti-collapse guarantee** via Cramér–Wold theorem — sifat yang tidak dimiliki regularizer heuristic lain.

## Formulasi SIGReg

### Setup
Misalkan $\boldsymbol{Z} \in \mathbb{R}^{N \times d}$ (N sampel, d dimensi embedding). Tujuan: enforce $\mathbb{P}_{\boldsymbol{Z}} \approx \mathcal{N}(0, \boldsymbol{I})$.

**Problem**: classical normality tests (Shapiro-Wilk, Kolmogorov-Smirnov multivariat) tidak scale ke high-$d$.

### Random projection ke 1D

Sample $M$ arah unit-norm acak $\boldsymbol{u}^{(m)} \sim \text{Unif}(\mathbb{S}^{d-1})$. Proyeksikan:

$$\boldsymbol{h}^{(m)} = \boldsymbol{Z} \boldsymbol{u}^{(m)} \in \mathbb{R}^N$$

Tiap $\boldsymbol{h}^{(m)}$ adalah sampel 1D. Sekarang bisa pakai univariate normality test.

### Epps–Pulley test statistic

Untuk tiap proyeksi, hitung Epps–Pulley test statistic — jarak L2 antara empirical characteristic function dan target $\mathcal{N}(0,1)$ characteristic function $\phi_0(t) = e^{-t^2/2}$:

$$T^{(m)} = \int_{-\infty}^\infty w(t) \, | \phi_N(t; \boldsymbol{h}^{(m)}) - \phi_0(t) |^2 \, dt$$

dengan $\phi_N(t; \boldsymbol{h}) = \frac{1}{N}\sum_n e^{i t h_n}$ (empirical characteristic function) dan $w(t) = e^{-t^2/(2\lambda^2)}$ weighting function.

Praktis: integral dikomputasi dengan quadrature trapezoidal di $[0.2, 4]$ (beberapa integration knots).

### Total SIGReg

$$\text{SIGReg}(\boldsymbol{Z}) \triangleq \frac{1}{M} \sum_{m=1}^M T^{(m)}$$

Di-minimize selama training bersama prediction loss.

## Jaminan teoretis: Cramér–Wold

**Theorem (Cramér & Wold 1936)**: dua distribusi multivariat identik ↔ semua proyeksi 1D-nya identik.

Konsekuensi:
$$\text{SIGReg}(\boldsymbol{Z}) \to 0 \text{ (asymptotic, } M \to \infty\text{)} \iff \mathbb{P}_{\boldsymbol{Z}} \to \mathcal{N}(0, \boldsymbol{I})$$

Matching semua 1D marginals sepanjang projeksi acak ≡ matching full joint distribution. Ini yang dimaksud LeWM paper sebagai **provable anti-collapse**.

**Catatan**: teorema asymptotic. Praktis $M$ finite (LeWM pakai $M = 1024$). Ablation paper menunjukkan performa **tidak sensitif** ke $M \geq 4$ — approximation sudah tight.

## Vs alternative anti-collapse regularizer

| Metode | Apa yang di-enforce | Jaminan | # hyperparameter |
|---|---|---|---|
| **Variance hinge** (VICReg) | Std per-dim ≥ $\gamma$ | Cegah output konstan | 1 |
| **Covariance off-diag=0** (VICReg, Barlow Twins) | Decorrelate dims | Cegah dimensional collapse | 1 |
| **Contrastive loss** (SimCLR, InfoNCE) | Negative separation | Cegah trivial constant | temperatur, #negatives |
| **Stop-gradient + EMA** (BYOL, DINO) | Asymmetry | Heuristic, no formal guarantee | EMA rate |
| **SIGReg** (LeWM) | **Full distribution = Gaussian** | **Cramér–Wold provable** | $\lambda$ (+ $M$ insensitive) |

**Pembeda utama SIGReg**: regularize full distribution (termasuk higher moments), bukan cuma 1st/2nd moment atau pairwise separation.

## Hubungan dengan metode lain

### VAE prior
VAE Gaussian prior: $KL[q(z|x) || \mathcal{N}(0, I)]$, dihitung per-sampel di encoder output. **Tidak sama dengan SIGReg**: VAE enforce per-sampel KL, SIGReg enforce **aggregate distribution** atas batch.

### Sliced Wasserstein distance
SW: $\mathbb{E}_{\boldsymbol{u}} W_2(\boldsymbol{u}^T \boldsymbol{Z}, \boldsymbol{u}^T \boldsymbol{Y})$ — projeksikan ke 1D, hitung Wasserstein 1D, rata-rata. Ide Cramér-Wold identik. SIGReg bisa dilihat sebagai **SW-variant dengan distance = Epps–Pulley ECF distance** instead of Wasserstein. Paper LeWM tidak mengeksplisitkan koneksi ini — bisa jadi arah perbandingan ke depan.

### Whitening / Barlow Twins
Whitening enforce $Cov(Z) = I$ (2nd moment match). SIGReg enforce lebih ketat — **semua moment via characteristic function**. Whitening terkait tapi lebih lemah.

### Normalizing flows
NF learn invertible map dari complex distribution ke Gaussian. SIGReg enforce Gaussian at output tanpa explicit invertibility — lebih lemah asumsinya, tapi lebih murah computational.

## Asumsi & keterbatasan

### Asumsi yang sering tidak diperiksa

1. **Isotropic**: mean 0, covariance $I$. Tidak ada direction bias. **OK untuk representation learning**, tapi mungkin tidak OK kalau ada structure yang memang anisotropic (misal temporal axis di video).

2. **Unimodal**: Gaussian unimodal. Fenomena multimodal (contact di robotics, phase transition) secara konsep tidak kompatibel dengan unimodal prior. Marginals per-direction random masih bisa "look Gaussian" karena averaging, tapi semantic multimodality hilang.

3. **Thin-tail**: Gaussian decay exponential. Fenomena heavy-tail (power law, extreme events) tidak tertangkap.

4. **Stationary**: SIGReg tipikal di-apply per-batch atau per-timestep. Tidak ada konsep non-stationary distribution.

### Keterbatasan empiris (dari LeWM Section 4.2)

- **Environment dengan intrinsic dim rendah**: paksa distribusi Gaussian di ruang latent dim tinggi merusak struktur. LeWM underperform di TwoRoom karena ini.
- **Step-wise vs trajectory-wise**: LeWM apply SIGReg per-timestep. Structure dependence antar timestep tidak di-enforce. Trajectory joint bisa non-Gaussian padahal marginals Gaussian.
- **Scalability ke $d$ besar**: belum diuji seberapa besar $M$ perlu growth untuk $d \to $ ribuan.

### Pertanyaan terbuka

1. **Non-Gaussian target distribution**: apakah bisa generalize SIGReg ke target apa saja (student-t untuk heavy-tail, mixture untuk multimodal, von Mises-Fisher untuk directional)? Setup algoritmis sama (proyeksi + 1D distance test), tinggal ganti $\phi_0$.

2. **Learned target distribution**: alih-alih fix target $\mathcal{N}(0, I)$, learn target bersama dengan representation. Risk: target jadi degenerate bersama encoder — kemungkinan perlu constraint tambahan.

3. **Information-theoretic interpretation**: apa relasi SIGReg dengan rate-distortion theory? Isotropic Gaussian adalah max-entropy untuk 2nd moment constraint — ini optimal dalam sense apa?

4. **Kapan Gaussian "lie flat"?**: di manifold dengan curvature (e.g., data di hypersphere), isotropic Gaussian tidak valid. Apakah perlu manifold-aware variant?

## Relevansi untuk riset kita

- **Template portable**: ide "proyeksi random + 1D test" adalah **modular**. Kita bisa adopt untuk text embedding dengan target distribusi yang berbeda.
- **Arah serang**: "Beyond Gaussian" adalah research angle yang natural. Kalau LeWM stuck di low-intrinsic-dim environment karena Gaussian assumption, variant yang address ini bisa jadi kontribusi.
- **Informasi-teoretik framework**: koneksi SIGReg ke rate-distortion, predictive information — belum ada. Bisa jadi paper teoretik sendiri.

## Temuan empiris risetdasar (thesis v4, FALSIFIED 2026-06-10)

SIGReg diuji sebagai **post-training regularizer** pada pretrained BERT (eksperimen run 1-10 + post-hoc, `experiments/results.tsv`; kronologi di [log](../log.md)):

- **Bekerja sebagai dimaksud secara lokal**: gain retrieval STS-B kausal (+6.5pp ± 0.5 R@1, n=5 seed; ablation λ=0 → +0.0pp), bukan artefak mean-shift, stabil dengan stop-grad pada pred target.
- **Tapi didominasi whitening post-hoc** di semua rezim: in-domain whitening gratis ≥ SIGReg; pada domain shift genuine (BEIR SciFact), post-training APA PUN di korpus sempit menghancurkan retrieval (catastrophic forgetting; λ=0 bahkan lebih buruk dari SIGReg) sementara whitening aman karena linear invertible.
- **Anomali mekanistik** (pertanyaan terbuka #7-8 di [open-questions](../open-questions.md)): SIGReg menaikkan retrieval sambil MENURUNKAN effective rank — kontradiksi dengan narasi "isotropi → retrieval"; dan `cos_random` (metrik anisotropy standar) terbukti didominasi komponen mean.
- **Lesson**: regularizer dengan jaminan asymptotic elegan tetap bisa kalah dari heuristik invertible yang murah pada use-case praktis; jaminan Cramér–Wold tidak melindungi dari forgetting di weight-space.

## Lihat juga

- [Representation Collapse](collapse.md) — konteks masalah.
- [JEPA](jepa.md) — arsitektur utama yang pakai SIGReg.
- [VICReg](vicreg.md) — alternative per-dimension regularizer.
- [End-to-End JEPA](end-to-end-jepa.md) — pipeline yang SIGReg enable.
- [LeWM](../sources/lewm.md) — paper yang introduce SIGReg di world-model context (Balestriero & LeCun 2025 LeJEPA adalah originator mathematical-nya, belum di-ingest).
