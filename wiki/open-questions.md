---
type: open-questions
created: 2026-04-23
updated: 2026-06-10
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

## Pertanyaan dari eksperimen

### Dari run 1-9 SIGReg-post (2026-04-23) + review (2026-06-10)

1. ~~**Isolasi kausal gain retrieval**: run 8 (λ=0) dijalankan SEBELUM metrik retrieval ada...~~ — **TERJAWAB (2026-06-10, run 10)**: λ=0 + retrieval eval memberi R@1 **+0.0pp** (vs SIGReg +7.2pp). Gain retrieval kausal dari SIGReg. Lihat [log](log.md).

2. ~~Apakah penurunan cos_random sebagian besar efek **mean-shrinking**?~~ — **TERJAWAB SEBAGIAN (2026-06-10, posthoc_baseline.py)**: REFUTED untuk retrieval — centering menurunkan cos_random ke 0.05 tapi R@1 -0.8pp, jadi efek SIGReg bukan mean-shift murahan. TAPI sub-pertanyaan mekanistik tetap terbuka: **paradoks eff_rank** (target N(0,σ²I) tapi eff_rank TURUN 0.067→0.040) belum dijelaskan — butuh singular value spectrum plots.

2b. ~~Bisakah SIGReg mengalahkan whitening di in-domain fair comparison?~~ — **TERJAWAB: TIDAK (2026-06-10 sore, `sigreg_indomain.py` + `beir_eval.py`)**. In-domain fair (fit STS-B train): whitening R@1 0.818 ≥ SIGReg 0.811, Pearson 0.730 > 0.646. BEIR SciFact: SIGReg-wikitext -8.9pp (catastrophic forgetting; λ=0 lebih buruk: -11.8pp) sementara whitening aman di kedua rezim. **Thesis v4 FALSIFIED → Path B ditutup.** Lihat [log](log.md).

### Benang baru pasca-falsifikasi v4 (2026-06-10) — kandidat riset dasar genuine

7. ~~**Apa yang sebenarnya membuat embedding "retrievable"?**~~ — **TERJAWAB (2026-06-11, spectral surgery)**: bukan isotropi, bukan rogue dimensions universal. Top ~16 PC in-domain = sumbu cluster/genre yang **reliabel (ρ PC0=0.94) tapi anti-diskriminatif (margin hard-negative PC0 NEGATIF)**; dominasi variansinya menenggelamkan mid-spectrum tempat diskriminasi hidup. Perlakuan optimal task-dependent (paraphrase: buang head; corpus retrieval: ratakan, softwhiten-0.75 > full whitening); sumbu korpus-spesifik (subspace head antar korpus ~ortogonal). Replikasi BERT+DistilBERT. Paradoks eff_rank = artefak domain pengukuran. Lihat [retrievability-spectrum](concepts/retrievability-spectrum.md) + [log](log.md). **Sub-pertanyaan yang masih terbuka** → #9-11.

8. **Lossy vs invertible adaptation**: post-training (lossy, menyentuh bobot) merusak OOD secara permanen; transform post-hoc (invertible) aman. Di mana garis batasnya — bisakah adaptasi weight-space dibuat "provably information-preserving"? Dan kenapa SIGReg memitigasi catastrophic forgetting relatif pred-loss murni (0.076 vs 0.047 nDCG@10)? Update 2026-06-11: ditemukan juga bahwa suppression weight-space TRANSFER antar basis (SIGReg-wikitext +6pp di STS-B) sementara PCA-wikitext tidak (+1pp) — adaptasi bobot menemukan arah yang lebih general dari basis PCA korpus. Kenapa?

### Dari spectral surgery (2026-06-11) — lanjutan #7

9. ~~**Apakah contrastive fine-tuning (SBERT dkk.) bekerja karena melakukan realokasi spektral yang sama di weight space?**~~ — **TERJAWAB: YA (2026-06-11 sore, `spectral_contrastive.py`)**. MiniLM+MPNet: margin head ≥ 0 (vs BERT -0.17), dominasi top-16 turun 45%→24-29%, post-hoc tidak menolong lagi (SciFact malah rusak), dan ρ + between-cluster head TETAP tinggi → **reallocation, bukan removal**. Prinsip umum terkonfirmasi 4 encoder × 2 task. Sub-pertanyaan baru → #12.

12. **Dekomposisi gap contrastive** — **TERJAWAB SEBAGIAN (2026-06-11 malam, `spectral_reallocator.py`)**: W linear di atas BERT BEKU + 1.1K pasangan gold STS-B → R@1 0.8409 = **81% gap BERT→MiniLM tertutup** (fitur sudah ada; alokasi yang dipelajari) dan OOD-neutral (SciFact -0.2pp meski cond(W)=55K — vs SIGReg weight-training -8.9pp). TAPI pasangan generik wikitext-span GAGAL total (≈ shuffled control) → **kualitas pasangan (struktur confusable) = binding constraint**, bukan kapasitas linear. Yang masih terbuka → #13.

13. **Sisa gap corpus-retrieval** — **(a) TERJAWAB (2026-06-11 malam #2)**: pasangan judul↔abstrak unsupervised dari korpus sendiri + W linear beku → SciFact **0.421** (53% gap tertutup; +8pp di atas post-hoc terbaik; 3 seed) dan bonus transfer +4-5pp ke STS-B (realokasi learned lebih general dari PCA — relevan #8). Sisa 47% gap (0.421→0.647) masih terbuka: (b) hard-negative mining / skala-diversitas pasangan; (c) nonlinearitas genuine. Dekomposisi shuffled: ~6pp dari penyelarasan generik subspace, ~19.5pp dari struktur pasangan.

10. **Prediktor skalar lintas-basis**: M first-order (fixed hard negatives) gagal cross-family (Spearman -0.58). Versi yang memodelkan perubahan covariance eval di bawah transform — closed form atau perlu iterasi? Kalau ketemu: satu angka yang memprediksi efek transform linear apa pun pada retrieval.

11. **Sisi generatif**: kalau retrievability = penataan sumbu dominan relatif confusable set, representasi/objective seperti apa yang MENATA sumbu dominannya selaras task secara native (tanpa post-hoc)? Ini jembatan potensial dari benang embedding ke seleksi paradigma manifesto §4.

3. **Kenapa SIGReg loss TIDAK turun selama training?** Di run 9, sigreg ~0.075 flat dari step 0 sampai 1500 (di run λ=0, sigreg malah naik 0.21→0.25). Regularizer yang loss-nya stagnan tapi "berefek" perlu penjelasan mekanistik — apakah ia hanya menahan drift, atau gradient-nya didominasi komponen tertentu (scale/mean)?

4. **Kekuatan statistik**: retrieval eval hanya 264 query (gold ≥ 4 STS-B dev); +7.2pp ≈ 2.6σ single-seed. Berapa variance antar seed? (Multi-seed belum dijalankan.)

5. **Apakah efek bertahan/tumbuh pada scale?** 2.4M token + 1500 steps adalah feasibility regime. WikiText-103 + 5000-10000 steps: efek grow, plateau, atau collapse? (HANDOFF gap C/G.)

6. **Trade-off klasifikasi sebenarnya**: STS-B Pearson -0.01 adalah satu-satunya sinyal klasifikasi. MNLI/SST-2/QQP linear probe belum diukur — F1 (Zipfian damage) baru terbantah di satu metrik.
