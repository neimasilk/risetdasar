---
type: concept
created: 2026-04-23
updated: 2026-04-23
sources: [lecun-2022-path-ami, lewm]
tags: [jepa, ssl, ebm, core]
---

# JEPA — Joint-Embedding Predictive Architecture

## Ringkasan

**JEPA** adalah arsitektur self-supervised untuk learning world model yang **memprediksi di representation space, bukan di input space**. Inti kontribusi LeCun 2022 dan "centerpiece" paper-nya.

```
x → Enc_x → s_x ─┐
                 ├──→ Pred(s_x, z) → s̃_y ─┐
z ───────────────┘                         ├─→ D(s_y, s̃_y) = energy
                                y → Enc_y → s_y ─┘
```

Energy:
$$E_w(x, y, z) = D(s_y, \text{Pred}(s_x, z))$$

## Apa yang membedakan JEPA dari alternatif

| Arsitektur | Prediksi di | Bisa skip detail irrelevant? | Collapse risk? |
|---|---|---|---|
| Generative (VAE, DAE, MAE) | Input space (pixel/token) | ❌ Harus predict semua | Bervariasi |
| Auto-encoder (AE) | Reconstruct $y$ | ❌ | Ya (kalau $s_y$ besar) |
| Joint Embedding (Siamese) | Similarity | ✓ | Ya |
| **JEPA** | **Representation space** | **✓** | **Ya (butuh non-contrastive reg)** |

**Klaim advantage JEPA (LeCun 2022):**
1. **Prediksi di representation space** — encoder $Enc_y$ bebas eliminate detail yang sulit/irrelevant (texture carpet, daun pohon bergerak angin). Generative models dipaksa prediksi semua → blur.
2. **Non-generative** — tidak perlu sampling $y$, langsung compute energy.
3. **Multi-modality** handled via (a) encoder invariance atau (b) latent $z$.

## Komponen

- **Enc_x, Enc_y**: dua encoder (boleh shared, boleh tidak). $x, y$ bisa beda modalitas (video + audio).
- **Pred(s_x, z)**: predictor, output $\tilde{s}_y$ — prediksi representasi $y$.
- **Latent z**: optional; parametrize multi-modality.
- **D(·, ·)**: divergence (biasanya L2) antara $s_y$ dan $\tilde{s}_y$.

## Training non-contrastive (Section 4.5 LeCun 2022)

Empat kriteria:
1. **Max info $s_x$ tentang $x$** — cegah $s_x$ konstan.
2. **Max info $s_y$ tentang $y$** — cegah $s_y$ konstan.
3. **Make $s_y$ predictable from $s_x$** — prediction loss.
4. **Min info content latent $z$** — cegah $z$ "cheat" dengan copy $y$.

Kriteria 1,2,4 cegah collapse. Kriteria 3 = supervision signal.

**Instansiasi konkret**: [VICReg](vicreg.md), Barlow Twins.

## Training contrastive (dimungkinkan tapi tidak dianjurkan)

JEPA bisa dilatih contrastive — tapi LeCun argumen di high dim terlalu inefficient. Instansiasi di paper LeCun 2022 semua non-contrastive.

## Multi-modality: dua cara

### (a) Encoder invariance
$Enc_y$ di-desain punya invarian (misal equivariant to certain transforms). Banyak $y$ map ke $s_y$ yang sama. Semua punya energy sama rendah.

### (b) Latent variable z
Predictor pakai $z$ untuk encode "info yang tidak ada di $x$ tapi perlu untuk prediksi." Saat training, $z$ di-infer (argmin). Saat inference/planning, $z$ di-sample dari distribusi (parametrized oleh regularizer).

**Regularisasi $z$** wajib — kalau $z$ terlalu high-capacity, dia bisa "copy" $y$ ke predictor dan bikin energy nol everywhere → collapse.

Strategi regularisasi:
- Diskritisasi/quantization (VQ-VAE).
- Rank minimization.
- Sparsification (L1).
- VAE-style noise (prior).

## JEPA vs LLM — framing penting

LLM = autoregressive generative di token space. JEPA = non-generative di representation space. LeCun argument: LLM "wasteful" karena harus predict detail token exact, padahal banyak kemungkinan equally valid.

Counter-argument (yang belum diresponse di paper): tokens ARE the abstraction — pemilihan BPE/tokenization sudah membuang banyak detail pixel. Jadi LLM is already doing prediction di abstract space. Pertanyaannya: apakah abstraksinya cukup?

Ini adalah titik yang menarik untuk riset — JEPA-style untuk text? Apa encoder-nya? Apa predictor-nya?

## Instansiasi konkret

- **I-JEPA** (Assran et al. 2023) — untuk gambar. Pakai EMA + stop-gradient.
- **V-JEPA / V-JEPA 2** (Meta 2024/2025) — untuk video. Pakai EMA + stop-gradient.
- **PLDM** (Sobal et al. 2022) — end-to-end JEPA dengan VICReg 7-term loss. Fragile, 6 hyperparameter.
- **DINO-WM** (Zhou et al. 2025) — frozen DINOv2 encoder + learn predictor. Bounded oleh pretraining knowledge.
- **[LeWM](../sources/lewm.md)** (Mar 2026) — **end-to-end from pixels tanpa stop-grad/EMA/frozen encoder**. 2-term loss (prediction + SIGReg). 1 hyperparameter tunable.

Lihat halaman sumber masing-masing.

## Revisi pemahaman dari LeWM (2026)

Sebelum LeWM, praktik JEPA empiris mengandalkan **salah satu dari tiga pilihan**:
1. **EMA + stop-gradient** (I-JEPA, V-JEPA, BYOL-style) — asimetri dan target stabilization.
2. **Frozen pretrained encoder** (DINO-WM) — tidak end-to-end, terikat pretraining domain.
3. **Multi-term regularizer** (PLDM/VICReg) — 6+ koefisien, fragile, butuh grid search $O(n^6)$.

LeWM menunjukkan **opsi keempat mungkin**: 
4. **Distribution-matching regularizer** (SIGReg via Cramér–Wold) — 1 hyperparameter, provable anti-collapse.

Ini **menggeser frontier**: JEPA tidak harus punya asymmetric architecture, target network, atau multi-term loss. Prediction loss + anti-collapse regularizer yang kuat sudah cukup. Konsekuensinya:
- **Klaim "JEPA needs EMA" menjadi lebih lemah** — itu bukan necessity, itu salah satu cara.
- **JEPA mendekati minimal form-nya**: encoder + predictor + 2-term loss. Ini yang dimimpikan LeCun 2022 di posisi paper.
- **Ruang desain terbuka**: sekarang ada kompetisi antara "EMA-style stabilization" vs "distribution matching" vs "frozen foundation". Trade-off mana yang menang di domain apa adalah open question.

## Pertanyaan terbuka

- **JEPA untuk text/bahasa** — belum ada implementasi yang mature. Apa encoder yang tepat? Apa "$x$ dan $y$" untuk teks?
- **Rasio optimal info $s_x, s_y$ vs info $z$** — secara informasi-teoretik.
- **Hubungan JEPA dengan rate-distortion theory** — optimal encoder adalah yang memaksimalkan info yang predictable + meminimalkan info yang tidak.
- **Apakah JEPA bisa di-scale ke hierarki dalam (H-JEPA 10+ level)?** Paper hanya sketsakan 2 level.

## Lihat juga

- [Energy-Based Models](energy-based-models.md)
- [Self-Supervised Learning](self-supervised-learning.md)
- [Representation Collapse](collapse.md)
- [VICReg](vicreg.md)
- [Hierarchical JEPA](hierarchical-jepa.md)
- [World Model](world-model.md)
- [LeCun 2022 AMI](../sources/lecun-2022-path-ami.md)
