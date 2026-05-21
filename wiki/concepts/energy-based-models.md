---
type: concept
created: 2026-04-23
updated: 2026-04-23
sources: [lecun-2022-path-ami]
tags: [ebm, ssl, core, theory]
---

# Energy-Based Models (EBM)

## Ringkasan

**EBM** adalah paradigma di mana model merepresentasikan dependensi antar variabel melalui **scalar function** $F_w(x, y)$ — disebut *energy*. Energi rendah = $x$ dan $y$ compatible. Energi tinggi = incompatible.

- **Inference** = cari $y$ yang minimize $F_w(x, y)$ given $x$.
- **Learning** = bentuk landscape energi sehingga data points di region low-energy, region lain high-energy.

**Kunci:** EBM **tidak perlu** diinterpretasikan secara probabilistik. LeCun secara eksplisit meninggalkan Gibbs/Boltzmann normalization sebagai fundamental. Energi adalah objek primer.

## Kenapa EBM di framework LeCun

EBM adalah rumus yang tepat untuk dependencies **multi-modal**: satu $x$ bisa compatible dengan banyak $y$ (misal: video clip $x$ punya banyak continuations $y$ yang masuk akal). Model generative "klasik" terpaksa output *satu* prediksi dan itu jadi rata-rata blur dari semua kemungkinan. EBM cukup bilang "semua itu low energy" tanpa harus generate.

Formula sentral (dari [LeCun 2022](../sources/lecun-2022-path-ami.md)):
$$F_w: \mathcal{X} \times \mathcal{Y} \to \mathbb{R}$$

Untuk pattern completion: $y$ bagian yang unobserved dari input, $x$ yang observed. Untuk video prediction: $x$ = past, $y$ = future.

## Latent-variable EBM (LVEBM)

Ketika multi-modality-nya butuh informasi tambahan yang tidak di $x$, tambahkan latent $z$:
$$E_w(x, y, z)$$
$$F_w(x, y) = \min_{z \in \mathcal{Z}} E_w(x, y, z)$$

$z$ parametrize "kemungkinan" — misal arah mobil di perempatan: $z=0$ kiri, $z=1$ kanan.

**Catatan teoretis**: $F_w(x,y) = \min_z E$ adalah zero-temperature free energy. Ada versi softer: $F_w(x,y) = -\frac{1}{\beta}\log \int e^{-\beta E} dz$ (tapi LeCun tidak suka tergantung pada framing ini).

## Training: contrastive vs regularized

### Contrastive methods
Push down energy pada sampel training $(x, y)$, push up energy pada sampel "kontrastif" $(x, \hat{y})$.

Loss umum (triplet):
$$L(w, x, y, \hat{y}) = H(F_w(x,y), F_w(x, \hat{y}), m(y, \hat{y}))$$

Atau batch form — InfoNCE:
$$L = F_w(x,y) + \log\left[\exp(-F_w(x,y)) + \sum_k \exp(-F_w(x, \hat{y}_k))\right]$$

Contoh konkret: Siamese nets, InfoNCE, MoCo, SimCLR, CPT, GAN (generator = contrastive sampler), DAE/MAE.

**Masalah:** di dimensi tinggi, jumlah sample contrastive yang dibutuhkan untuk cover "semua tempat yang bukan data" tumbuh **eksponensial** dengan dimensi. Kutukan dimensi.

### Regularized methods
Push down energy training + **minimize volume ruang yang bisa menerima low energy**. Regularizer mengukur "volume low-energy region" dan di-minimize.

Energy landscape "shrink-wrap" high-data-density regions. Tidak perlu sampel kontrastif.

Contoh:
- **Sparse coding / sparse auto-encoders** — L1 penalty on code.
- **VAE** — noise pada latent.
- **VICReg, Barlow Twins** — variance + covariance regularization di embedding.
- **Dimensionality reduction** (PCA, implicit rank-min AE).

**Klaim LeCun**: regularized methods > contrastive methods di long run karena bebas dari curse of dimensionality.

## Collapse problem

Kalau kita train EBM tanpa provision cukup, energy bisa collapse jadi flat/konstan — semua $y$ dapat energi sama rendah, model jadi useless. Lihat [Representation Collapse](collapse.md).

## Koneksi dengan probabilistik & ML lain

- **EBM ↔ Gibbs/Boltzmann**: $p(x,y) = \frac{1}{Z} e^{-F(x,y)}$. Tapi $Z$ sering intractable.
- **EBM ↔ Max likelihood generative**: max likelihood generative = contrastive EBM.
- **EBM ↔ discriminative**: classifier logit = negative energy per class.
- **EBM ↔ reasoning**: many classical reasoning (satisfaction, constraint solving) = energy minimization.

Jadi EBM adalah framework yang **mempersatukan** banyak paradigma — probabilistic modeling, discriminative learning, logical reasoning, optimal control.

## Referensi

- [LeCun 2022 AMI](../sources/lecun-2022-path-ami.md) — framing di konteks AMI.
- (Menunggu ingest) LeCun et al. 2006 "A Tutorial on Energy-Based Learning" — teori dasar & taksonomi loss.
- (Menunggu ingest) Paper-paper turunan untuk implementasi (VICReg, I-JEPA, LeWM).

## Pertanyaan terbuka

- Apakah claim "regularized > contrastive di dimensi tinggi" robust di semua domain, atau ada kelas masalah di mana contrastive tetap unggul?
- Bagaimana formulasi EBM untuk data simbolik/diskrit (text, graf, kode)?
- Bisakah energy function dilearn dari datastream streaming tanpa re-training from scratch?
