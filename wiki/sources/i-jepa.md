---
type: source
created: 2026-04-23
updated: 2026-04-23
sources: [lecun-2022-path-ami]
tags: [jepa, ssl, vision-transformer, masked-image-modeling, cvpr2023]
authors: [Mahmoud Assran, Quentin Duval, Ishan Misra, Piotr Bojanowski, Pascal Vincent, Michael Rabbat, Yann LeCun, Nicolas Ballas]
year: 2023
venue: CVPR 2023
url: https://arxiv.org/abs/2301.08243
status: ingested-full
---

# I-JEPA — Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture

## Ringkasan

Instansiasi konkret pertama [JEPA](../concepts/jepa.md) (LeCun 2022) untuk domain citra. Dari satu *context block* gambar, prediksi representasi dari beberapa *target block* di gambar yang sama — prediksinya **di representation space, bukan pixel space**.

Dua pilihan desain krusial:
1. **Multi-block masking**: sampel $M{=}4$ target block cukup besar (scale 0.15-0.2, aspect 0.75-1.5), context block besar (scale 0.85-1.0) dengan region overlap di-buang.
2. **Target di output target-encoder, bukan di input**. Target-encoder = EMA dari context-encoder (asimetris, pengaruh BYOL/DINO).

Headline: ViT-H/14 di ImageNet pretraining <72 jam di 16 A100; **81.1% linear probe** di ImageNet (ViT-H/16 @ 448). Konsisten mengalahkan MAE dan data2vec; kompetitif dengan iBOT/DINO **tanpa view augmentation apa pun**.

## Kontribusi utama

1. **Arsitektur JEPA untuk citra**: context encoder, target encoder (EMA), predictor (narrow ViT). Loss L2 sederhana di representation space. Tidak ada decoder pixel, tidak ada contrastive loss, tidak ada view augmentation.
2. **Multi-block masking sebagai inductive bias semantik**: ablation Table 6 menunjukkan strategi masking "salah" (random, rasterized) menghancurkan linear probe (15-20% vs 54.2% untuk multi-block).
3. **Masking di output target-encoder, bukan input** (Table 11: 67.3 vs 56.1): compute target dari gambar utuh, baru ambil patch di lokasi target.
4. **Skalabilitas**: ViT-H/14 I-JEPA pakai compute lebih sedikit dari ViT-S/16 iBOT. Konvergensi ~5× lebih cepat dari MAE per epoch.
5. **Kuat di low-level tasks**: I-JEPA unggul di Clevr/Dist (depth) vs DINO/iBOT yang kehilangan info lokal karena view-invariance.

## Arsitektur

### Tiga jaringan
- **Context encoder** $f_\theta$: ViT standar. Hanya memproses visible context patches.
- **Target encoder** $f_{\bar\theta}$: ViT standar, weights = EMA dari context encoder (momentum 0.996 → 1.0 linear).
- **Predictor** $g_\phi$: narrow ViT, embed dim 384 (lebih kecil dari encoder). Depth 6-16 tergantung backbone. Input: output context + learnable mask tokens + positional embedding di lokasi target. Output: patch-level prediction.

Tidak ada `[CLS]` token. Evaluasi pakai average-pool atas patch output target-encoder.

### Forward pass

1. Sampel $M{=}4$ target blocks $B_1, \ldots, B_M$, scale $(0.15, 0.2)$, aspect $(0.75, 1.5)$.
2. Sampel 1 context block scale $(0.85, 1.0)$; buang overlap dengan target.
3. Target-encoder run di **full image**: $s_y = f_{\bar\theta}(y)$, ambil patch $s_y(i)$ di lokasi $B_i$.
4. Context-encoder run di visible patches: $s_x = f_\theta(x_{\text{context}})$.
5. Predictor run $M$ kali, satu per target block: $\hat{s}_y(i) = g_\phi(s_x, \{m_j\}_{j \in B_i})$.
6. Loss L2 rata-rata patch-level:
$$\mathcal{L} = \frac{1}{M}\sum_i \frac{1}{|B_i|}\sum_{j \in B_i} \|\hat{s}_{y_j} - s_{y_j}\|_2^2$$

### Mencegah collapse — tanpa regularizer eksplisit

I-JEPA mengandalkan **asimetri arsitektural**: (a) target encoder EMA + stop-gradient (BYOL/DINO/MoCo), (b) predictor narrow bottleneck. Tidak pakai VICReg-style regularizer.

**Klaim saya (bukan dari paper):** bukti ketiadaan collapse hanya indirect (downstream probe). Tidak ada analisis spektrum covariance atau feature rank. Gap metodologis.

## Training (default ImageNet-1K)

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW |
| Batch size | 2048 |
| LR | $10^{-4} \to 10^{-3}$ warmup 15 ep, cosine ke $10^{-6}$ |
| Weight decay | $0.04 \to 0.4$ linear |
| EMA momentum | $0.996 \to 1.0$ |
| Epochs | 300-600 |
| Augmentation | Hanya horizontal flip + random resized crop (NO view aug) |

## Eksperimen kunci

### Linear probe ImageNet-1K (Table 1)
| Method | Arch | Epochs | Top-1 |
|---|---|---|---|
| MAE | ViT-H/14 | 1600 | 77.2 |
| data2vec | ViT-L/16 | 1600 | 77.3 |
| **I-JEPA** | **ViT-H/14** | **300** | **79.3** |
| **I-JEPA** | **ViT-H/16 @ 448** | **300** | **81.1** |
| DINO (w/aug) | ViT-B/8 | 300 | 80.1 |
| iBOT (w/aug) | ViT-L/16 | 250 | 81.0 |

### Ablations kunci
- **Target di repr space vs pixel** (Table 7): 66.9 vs 40.7. **Core finding paper.**
- **Masking strategy** (Table 6): multi-block 54.2 vs rasterized 15.5 vs random 17.6. 3× swing.
- **Masking output vs input** (Table 11): 67.3 vs 56.1.
- **# target blocks** (Table 10): 1→9.0, 2→22.0, 4→54.2. Monotonically better.
- **Predictor depth** (Table 12): 6→64.0, 12→66.9.
- **Predictor width** (Table 14): narrow (384)→70.7, wide (1024)→68.4. Bottleneck membantu.

## Kritik / keterbatasan

### Yang diakui paper
- Overhead ~7%/iter vs MAE (butuh forward target encoder). Di-offset konvergensi cepat.
- Fine-tuning full ImageNet kalah dari MAE (87.1 vs 87.8) — pixel-level reconstruction masih unggul di regime ini.

### Kritik saya
1. **Tidak ada collapse diagnostic rigorous.** Hanya proxy via linear probe. Apakah I-JEPA di ambang collapse di scale tertentu?
2. **Predictor sebagai black box.** Klaim "bottleneck forces abstract prediction" = folk wisdom tanpa mechanism.
3. **Hanya pretraining ImageNet.** Belum di web-scale data; strategy masking 0.15-0.2 mungkin tidak generalize ke distribusi non-object-centric.
4. **Latent variable $z$ tidak direalisasikan.** Figure 2(c) JEPA punya $z$; I-JEPA kolapskan $z$ jadi mask token + pos embed *deterministic*. Ini *degenerate* JEPA — tidak ada stochasticity/multi-modality di predictor. Untuk task inherent uncertainty, ini akan menggigit.
5. **Single-level.** [H-JEPA](../concepts/hierarchical-jepa.md) tidak diuji.
6. **Context sampling sederhana.** Selalu 1 blok kontigu. Tidak ada multi-scale/cross-image context.
7. **Tidak ada evaluasi robustness** (ImageNet-C/A/distribution-shift).

## Relevansi untuk riset kita

### Poin koneksi
- **Validasi JEPA di non-NLP**. Bukti empiris pertama bahwa prediction-in-embedding + asymmetric EMA bisa beat generatif tanpa augmentation.
- **Multi-block masking = structured masking**. Bentuk masking = inductive bias kuat. Analog di NLP: apakah multi-span/sentence-level/paragraph-level block di representation space beat token-level MLM? **Belum ada paper eksplisit**.
- **Masking di output encoder, bukan input**. Belum ada analog di text. Ide: encode full document dengan target encoder, predict representation span yang di-hide. Mahal tapi potensial breakthrough long-range semantic.
- **No contrastive, no augmentation**. Di NLP augmentasi text mahal/artifacty. JEPA-style bisa jadi jalan keluar.

### Gap yang bisa diserang
1. **Text-JEPA dengan multi-block masking**: belum ada instansiasi. data2vec terdekat tapi masih masked-input style.
2. **Latent $z$ probabilistic riil**: VAE-JEPA / flow-JEPA / diffusion-in-embedding untuk high-uncertainty prediction. Belum diserang.
3. **H-JEPA for text**: token→phrase→sentence→paragraph di embedding spaces berbeda.
4. **Collapse diagnostic principled** untuk JEPA family — tool yang bisa jadi standard komunitas.

### Peringatan
Substansi I-JEPA = (a) EMA target encoder dari BYOL/DINO, (b) patch-level prediction di embedding dari data2vec, (c) multi-block masking (baru). "JEPA framework" LeCun berfungsi sebagai narrative skeleton — heavy-lifting = Meta engineering. Untuk godfather-level: tidak perlu "ikut" JEPA, perlu *overtake* dengan formulasi lebih baik.

## Lihat juga

- [JEPA](../concepts/jepa.md)
- [Masked Image Modeling](../concepts/masked-image-modeling.md)
- [Target Encoder EMA](../concepts/target-encoder-ema.md)
- [Multi-Block Masking](../concepts/multi-block-masking.md)
- [Collapse](../concepts/collapse.md)
- [Hierarchical JEPA](../concepts/hierarchical-jepa.md)
- [Yann LeCun](../entities/yann-lecun.md)
- [Mahmoud Assran](../entities/mahmoud-assran.md)
- [I-JEPA model card](../entities/i-jepa.md)
