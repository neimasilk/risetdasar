---
type: open-questions
created: 2026-04-23
updated: 2026-04-23
---

# Open Questions

Daftar pertanyaan terbuka yang layak diserang. Ditambah setiap ingest / query / lint. Pertanyaan yang terjawab dipindahkan ke halaman konsep atau sumber.

## Pertanyaan starter (sebelum ingest pertama)

Ini pertanyaan awal yang kita bawa ke ingest paper pondasi. Akan di-refine/replace setelah baca.

### Arah LeCun secara umum
- Kenapa tepatnya LeCun bilang LLM "dead end"? Argumen teknisnya (bukan cuma intuisi) apa?
- Apa definisi "world model" yang operasional di paper LeCun? Bedanya dengan model generatif biasa?
- JEPA vs masked autoencoder vs contrastive learning — apa yang spesifik dibawa JEPA yang tidak bisa dicapai dua yang lain?

### Collapse & regularisasi
- Representation collapse di JEPA — akar masalahnya apa secara informasi-teoretik?
- Solusi existing (stop-grad, EMA, frozen encoder, Gaussian regularizer di LeWM) — mana yang paling fundamental vs yang paling "hacky"?
- Apakah ada formulasi anti-collapse yang *tidak* asumsi Gaussian di latent?

### JEPA untuk teks (bidang user)
- Kenapa belum ada JEPA text yang bener-bener sukses?
- Struktur "context + target + predictor" — analog text-nya apa? Masked span prediction di embedding space?
- Apakah JEPA text bisa di-evaluasi di task downstream standar NLP, atau butuh metrik baru?

### Planning & world model
- Planning di latent space — bagaimana definisi "goal" di latent? Spesifikasi energy-based vs implicit?
- Skala minimum untuk world model yang "useful"? Bisakah kita bikin di single GPU?

## Pertanyaan dari ingest

### Dari LeWM (Maes et al., Mar 2026) — ingest 2026-04-23

1. **Apakah asumsi isotropic Gaussian adalah "final form" anti-collapse, atau hackiness yang sekedar lebih elegan?** SIGReg solve masalah collapse empirically + secara asymptotic via Cramér–Wold, tapi pilihan $\mathcal{N}(0, I)$ adalah asumsi spesifik (unimodal, thin-tail, symmetric). Paper sendiri admit underperformance di TwoRoom karena low-intrinsic-dim mismatch. Apakah ada **formulasi anti-collapse yang agnostic terhadap target distribution** — misal information-bottleneck atau rate-distortion framework yang derive target distribution dari data, bukan fix-nya?

2. **Bisakah resep LeWM diangkat ke text / NLP?** Encoder ViT-Tiny works di pixel. Di text: encoder seperti apa (BERT-style masked? transformer encoder biasa?), apa "next-embedding" (next sentence? next span? next token in latent?), dan apa target distribution (Gaussian tidak natural di discrete-token-derived embedding — mungkin von Mises-Fisher di hypersphere, atau learned categorical)?

3. **Apa trade-off antara "no latent $z$" (LeWM) vs "latent $z$ untuk multimodality" (JEPA klasik LeCun 2022)?** LeWM deterministic predictor bekerja untuk control tasks yang quasi-deterministic. Tapi environment stokastik (dengan multiple plausible futures) tidak di-address. Menambahkan $z$ ke LeWM akan break provable anti-collapse guarantee (karena $z$ bisa cheat)?

4. **SIGReg di higher-dim encoder**: LeWM pakai $d = 192$ (ViT-Tiny). Di encoder yang lebih besar ($d = 1024+$), berapa $M$ projeksi yang perlu? Apakah Cramér–Wold approximation tetap tight, atau ada curse of dimensionality terselubung?

5. **Hubungan SIGReg dengan Sliced Wasserstein**: secara algoritmis sangat mirip (random projection + 1D comparison). Belum ada paper yang connect — bisa jadi kontribusi teoretik (misal: "SIGReg = Sliced characteristic-function distance"). Ini juga membuka: kenapa Epps-Pulley ECF bukan Wasserstein 1D atau KL 1D?

6. **End-to-end H-JEPA**: LeWM adalah flat JEPA. Long-horizon butuh hierarchy (LeCun 2022 H-JEPA). Apakah SIGReg bisa diterapkan per-level, atau level-level atas butuh distribution lain (e.g., mixture / discrete)?

## Takeaways dari LeWM

- **Yang LeWM SOLVE**: collapse di JEPA end-to-end tanpa stop-grad/EMA/frozen encoder. Provable via Cramér–Wold. Simplicity: 2-term loss, 1 hyperparameter, single GPU. Ini **menggeser frontier** — JEPA tidak lagi "arsitektur yang butuh banyak trik", melainkan "arsitektur dengan training recipe sederhana".
- **Yang LeWM TIDAK SOLVE**: (a) multimodality (no latent $z$, deterministic predictor); (b) long-horizon (autoregressive error accumulate); (c) non-Gaussian intrinsic structure (low-dim environment mismatch); (d) action-free setting (butuh action label); (e) multimodal learning beyond pixel+action (text, audio).
- **Gaussian assumption probably not final**: isotropic Gaussian adalah max-entropy untuk 2nd moment constraint — convenient tapi tidak "kebenaran fundamental". Dinamika multimodal, heavy-tailed, atau manifold-constrained tidak kompatibel. Ruang untuk formulasi yang lebih **informasi-teoretik dan data-driven** (learned target, rate-distortion derived) masih terbuka — paper ini menantang pembaca untuk temukan.
- **Koneksi ke NLP tidak trivial**: SIGReg Gaussian-at-Euclidean-embedding. Text embeddings tipikal berada di **hypersphere setelah normalization** (seperti CLIP, sentence-BERT). Direct port pakai SIGReg mungkin tidak bekerja; butuh varian directional statistics (von Mises-Fisher regularizer?). Ini justru **angle bagus untuk riset kita** — gap yang LeWM tidak sentuh.
- **Reproducibility**: 15M params di single L40S GPU, full framework (`stable-worldmodel` + `stable-pretraining`) tersedia. Ini paper pertama di lineage JEPA yang **reachable secara komputasional untuk repo eksperimen personal**.

### Dari I-JEPA (Assran et al., CVPR 2023) — ingest 2026-04-23

1. **Multi-block masking di representation space untuk text**: konkret, pretrain encoder+predictor pair di text dengan strategy — target = multiple large spans (2-4 span × 15-30 tokens), context = sisa dokumen, masking-at-output EMA target encoder. Apakah ini beat BERT MLM atau data2vec-text di linear probe GLUE/SuperGLUE? **Belum ada paper eksplisit** — gap langsung.

2. **Collapse diagnostic principled untuk keluarga asymmetric-EMA** (BYOL/DINO/I-JEPA): spectrum eigenvalue representation covariance, effective rank (Roy & Vetterli), dimensional collapse (Jing et al. 2022) diterapkan systematically. Bisa jadi tool standard komunitas.

3. **JEPA dengan latent variable $z$ probabilistic riil**: I-JEPA kolapskan $z$ jadi deterministic mask token. Untuk task dengan inherent multi-modal output (next-frame, continuation text, goal-conditioned policy), ini underfit. Pilihan: conditional VAE, diffusion di embedding, normalizing flow context→target. Mana tractable + worth-it dibanding deterministic?

### Dari V-JEPA 2 (Assran et al., Meta Jun 2025) — ingest 2026-04-23

1. **Hierarchical JEPA stage-wise dari V-JEPA 2 flat**: bisa diturunkan atau harus dilatih ulang? Kalau stage-wise feasible, jalan paling ekonomis ke long-horizon planning. Relasi dengan "temporal pyramid" di video understanding yang belum eksplisit di JEPA.

2. **Encoder/predictor JEPA untuk text sequence yang predict embedding masked segmen**, dengan metric empiris apa yang buktikan "lebih berguna" daripada next-token prediction di task reasoning / tool-use? V-JEPA 2 menantang dogma "supervisi bahasa perlu untuk representasi berguna" — tapi belum test ide itu di text-only.

3. **Kontribusi marginal predictor 300M vs encoder 1B** untuk kualitas planning di V-JEPA 2-AC. Kalau predictor kecil cukup, justifikasi modularitas kuat (satu encoder observasional besar + banyak predictor kecil per-domain). Kalau tidak, harus end-to-end — arsitektur beda.

### Dari EBM Tutorial (LeCun et al. 2006) — ingest 2026-04-23

1. **Good loss condition untuk regularized methods**: tutorial 2006 beri sufficient condition untuk margin-based + NLL. VICReg/Barlow Twins/SIGReg = "volume regularizer" yang tidak pakai pull-up eksplisit. Apa analog sufficient condition formal? Theorem: "energy surface benar iff regularizer $R(W)$ memenuhi X"?

2. **Arsitektur LV-EBM (#5) dengan latent diskrit/kategorikal** untuk JEPA text: text inherent diskrit; sampling $z$ diskrit lebih natural. Relasi dengan VQ-VAE / discrete latents speech modeling?

3. **Square-exponential / LVQ2 / MCE di era SSL modern**: head-to-head comparison dengan InfoNCE / NT-Xent di large-scale SSL — pernah dilakukan? Kalau belum, eksperimen kecil tapi berpotensi surprising (loss saturate lebih cocok untuk web-scale noisy?).

## Pertanyaan dari eksperimen (kosong)

_Belum ada eksperimen._
