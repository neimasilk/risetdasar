---
type: thesis
created: 2026-04-23
updated: 2026-06-10
status: draft-4.1 (v4 tervalidasi prototype run 9; revisi 4.1 = sinkronisasi dengan temuan empiris + posisi manifesto + uji isolasi kausal)
---

# Thesis kerja

_Updated setiap ingest/konsultasi/eksperimen yang menggoyang. North star untuk desain eksperimen._

## TL;DR (v4)

**"SIGReg-post"** = apply SIGReg as **post-training procedure** on pretrained BERT-class encoder to **transform anisotropic generative representations into isotropic collapse-free representations**. Attack Gao 2019 "Representation Degeneration Problem" with principled distribution-matching fix.

**NOT from-scratch pretraining** (that was v3, pivoted). Use existing BERT-base / ModernBERT-base as starting point.

**Contribution claim**: first application of provable distribution-matching regularizer (SIGReg from LeJEPA) to text encoder post-training. Demonstrates text anisotropy is solvable via principled method, not heuristic whitening (BERT-flow, SimCSE).

## Status empiris (run 1-10 + post-hoc, per 2026-06-10)

**Tervalidasi** (detail di [log](log.md) 2026-04-23 dan 2026-06-10, data di `experiments/results.tsv`):
- **Run 9 (GODFATHER)**: λ=0.1, 1500 steps, WikiText-2 → cos_random 0.77→0.39, **R@1 +7.2pp, R@5 +6.4pp, MRR +7.5pp**, Pearson cost -0.01.
- **Isolasi kausal (run 10, λ=0 + retrieval)**: continued-training tanpa SIGReg = **R@1 +0.0pp**. Gain retrieval murni dari SIGReg.
- **Bukan artefak mean-shift (post-hoc test)**: centering menurunkan cos_random ke 0.05 tapi R@1 -0.8pp → cos_random rendah per se ≠ retrieval; SIGReg melakukan sesuatu yang lebih dari mean-shrinking.
- **Transfer**: whitening fit-wikitext merusak STS-B retrieval (-2.7pp); SIGReg fit-wikitext memperbaikinya (+7.2pp). "Learned distribution-matching transfers; post-hoc whitening doesn't."

**Ancaman terbuka**:
- **Whitening transductive** (fit di korpus eval) R@1 +9.9pp > SIGReg +7.2pp — protokol beda, tapi fair in-domain comparison wajib sebelum klaim publikasi.
- **eff_rank turun** (0.067→0.040) padahal target N(0,σ²I) — mekanisme belum dipahami (spectrum plots pending).
- Single seed, 264 query (~2.6σ); BEIR & scale belum.

## Why pivot from v3 (from-scratch)

Triangulation from DeepSeek-R1 + Gemini-Pro 2.5:
1. **Compute reality**: RTX 4080 16GB × 3 months ≈ 1 PFLOP-day. data2vec-text used 16 GPUs × 400K steps. Matching-compute "from-scratch" = weeks of λ tuning vs catastrophic oscillation.
2. **Optimization flaw real** (both consultants agree): symmetric encoder without EMA → target dynamics oscillation.
3. **Gemini's Q7 alternative**: take pretrained base, apply post-training SIGReg → attack anisotropy directly. Compute-trivial in comparison.
4. **Theoretical payoff larger**: attacking known-hard problem (Gao 2019) with principled fix > "remove EMA from data2vec".

## Hypothesis (v4)

**H**: Applying SIGReg as post-training regularizer on a pretrained BERT-class encoder, with a simultaneous masked span prediction loss, will produce a new encoder whose representations are:
- (A) Significantly more isotropic (lower average cosine similarity between random sentence pairs, higher effective rank).
- (B) Better at retrieval (BEIR MSMARCO nDCG@10 improvement over base).
- (C) Competitive on classification (GLUE within 1% of base).
- All while converging in **≤ 24 hours on single RTX 4080**.

**Falsification**:
1. Anisotropy metric does not improve (effective rank stays similar, cosine sim between random pairs stays high).
2. Retrieval performance does not improve (≤ base model nDCG@10).
3. Classification performance catastrophically drops (>3% GLUE drop).
4. Training collapses (representations go to zero or constant).

## Methodology

### Base model
Default: `bert-base-uncased` (110M params, 768d, 12 layers). Fallback if ModernBERT-base not accessible. ModernBERT-base preferred (~150M, SOTA encoder 2024) if HF available.

### Post-training objective
```
L = L_pred + λ · SIGReg(pooled(Z))
```

- **L_pred**: Smooth L1 at masked span positions. Target = full-input encoded representation; online = masked-input encoded representation. Predictor = small 2-layer MLP on top of encoder output.
- ~~**SIGReg** applied on **POOLED representation only**... per Gemini: per-token destroys Zipfian hierarchy, tanks GLUE~~ — **REVISI empiris (run 5-7)**: SIGReg **token-level** pada target hidden bekerja sama baiknya; warning Gemini tidak termaterialisasi. Token-level dipakai (lebih banyak titik = sinyal lebih kuat).
- **Euclidean space, NO L2-norm during training**. L2-norm only at inference for cosine retrieval. Avoids Gemini's "spherical SIGReg impossibility".
- ~~**Fully symmetric encoder** (online = target weights). NO EMA, NO stop-gradient.~~ — **REVISI empiris (run 1-3)**: tanpa stop-grad sama sekali → shortcut collapse (run 1-2, cos→0.99). Yang benar: **weights tetap symmetric & NO EMA**, tapi **stop-grad (.detach()) HANYA pada target pred loss**; target forward HARUS dengan grad supaya gradient SIGReg mengalir (kalau dibungkus `no_grad`, SIGReg mati total — bug run 3-5).
- ~~**λ schedule**: λ = 0.5 first 10% steps (large-early-λ rescue per Gemini), decay cosine to 0.05.~~ — **REVISI empiris (run 1-2, 6-7)**: schedule besar-awal justru collapse; **λ = 0.1 konstan** adalah sweet spot.

### Masking
Multi-block span masking (I-JEPA style):
- 2-4 target spans per sequence.
- Span length 10-20 tokens.
- Context = rest of sequence minus overlapping regions.
- Masked positions replaced with `[MASK]` token embedding.

### Data
- Post-training corpus: ~~WikiText-103 (100M tokens)~~ → **WikiText-2-v1 (2.4M tokens)** — HF `wikitext-103-v1` segfault di Windows; 2.4M cukup untuk feasibility. WikiText-103 tetap rencana untuk eksperimen scale (gap C).
- Tokenizer: same as base model (bert-base-uncased tokenizer).
- Sequence length: 256 (fit batch 16-32 in RTX 4080).

### Evaluation
1. **Anisotropy metrics** (primary, label-free):
   - Average cosine similarity between random pairs of [CLS] or mean-pooled embeddings. Lower = more isotropic.
   - Effective rank via spectrum entropy of embedding covariance.
   - Singular value spectrum plot at step 0, 1k, 5k, 10k.
2. **Linear probe GLUE subset** (SST-2, STS-B, MNLI): quick signal.
3. **BEIR MSMARCO linear probe**: retrieval quality (nDCG@10).

### Success bars
- Anisotropy: effective rank ratio ≥ 0.7 (from likely ~0.3-0.5 for base BERT mid-layers).
- Retrieval: ≥ 5% improvement over base BERT on MSMARCO nDCG@10.
- Classification: within 1% of base GLUE avg.
- Training: ≤ 24 hours on RTX 4080, no collapse observed.

## Sub-theses

**S1 (Feasibility, 2 weeks)**: post-training converges stably on WikiText-103 with pool-level SIGReg + large-early-λ schedule. Anisotropy metrics improve monotonically. No collapse.

**S2 (Downstream, 3-4 weeks)**: improved anisotropy translates to:
- MSMARCO linear probe nDCG@10 improvement ≥ 5% vs base.
- GLUE linear probe within 1% of base.

**S3 (Ablation, 4-5 weeks, for publication strength)**:
- Remove SIGReg (λ=0) → should re-introduce anisotropy / not improve retrieval. Confirms SIGReg load-bearing.
- Remove L_pred (only SIGReg + token MLM) → should NOT improve retrieval. Shows representation prediction signal matters.
- Replace SIGReg with Weak-SIGReg (Gemini alternative, covariance-only) → may preserve Zipfian better. Test Gemini's prediction.
- Apply to different base models (distilbert, roberta-base, ModernBERT-base) → generality of method.

**S4 (Stretch, optional)**: derive Beta-CF for Uniform-on-sphere, implement true Spherical-SIGReg with L2-normalized training. Compare vs un-normed Euclidean SIGReg. Major theoretical contribution if works — but pragmatically, unnormalized version likely sufficient for publication.

## Fatal flaws to monitor

Per triangulated consultation:

**F1 (Gemini warning — primary)**: forcing isotropy destroys Zipfian hierarchy, tanks classification. ~~Mitigation: pool-level SIGReg only~~ — **empiris (run 5-9): token-level tidak men-tank STS-B** (cost hanya -0.01 Pearson); mitigasi yang sebenarnya load-bearing terhadap collapse adalah **stop-grad pada pred target**. Monitor tetap: GLUE gap vs base (belum diukur di luar STS-B). If >2% drop, pull back.

**F2 (DeepSeek — secondary)**: symmetric encoder target oscillation. **Mitigation**: pretrained initialization means encoder already in good local optimum; post-training drift is smaller than from-scratch. Plus large-early-λ schedule. Monitor: validation loss smoothness, representation drift metric between steps.

**F3**: SIGReg not load-bearing — maybe just the prediction loss alone is what drives representation change. **Mitigation**: explicit ablation (S3 plan) with λ=0.

## Publication strategy

Venue target (per Gemini consult):
- **ICLR / NeurIPS**: theoretical-architectural contribution (removing need for heuristic whitening, principled distribution matching for text).
- Not ACL/EMNLP (biased to massive LLM empirical results).

Required for "undeniable":
- Singular value spectrum plots showing anisotropy reduction over training.
- Ablation showing SIGReg load-bearing.
- Comparison vs SimCSE whitening, BERT-flow as baselines for anisotropy-reduction methods.
- Retrieval improvement on multiple BEIR tasks (not just MSMARCO).

## Komitmen

1. ~~Pool-level SIGReg only~~ → **Token-level SIGReg** (empiris run 5-7: setara/lebih baik, warning Gemini false).
2. **No L2-norm during training**. Keep Euclidean, avoid Beta-CF derivation.
3. ~~Large-early-λ schedule~~ → **λ=0.1 konstan** (empiris run 1-2 vs 7: schedule justru collapse).
4. **Ablation discipline**: every "SIGReg helped" claim must be tested with λ=0 **dengan metrik yang sama lengkap** — run 8 (λ=0) tidak punya retrieval eval, jadi klaim retrieval run 9 belum terisolasi kausal sampai rerun 2026-06-10.
5. **Post-hoc-baseline discipline** (baru, 2026-06-10): setiap klaim perbaikan representasi harus dibandingkan vs transform post-hoc termurah yang bisa meniru efeknya (mean-centering, whitening) — kalau gratis bisa menyamai, training tidak justified.
6. **In-domain vs transfer is moot here** — we ARE doing in-domain post-training (WikiText-2 saat ini).

## Eksekusi — RTX 4080 budget

~~Estimasi awal WikiText-103: 7-10h per konfigurasi.~~ **Realita (run 1-9)**: WikiText-2, batch 32 seq 256, 1500 steps ≈ **5 menit per run** (peak VRAM ~9GB). Puluhan konfigurasi per hari feasible. Scale ke WikiText-103 + 5000-10000 steps menyusul (gap C).

## Posisi terhadap manifesto (ditambahkan 2026-06-10)

Jujur per [manifesto](manifesto.md) §9.3: thesis v4 **melanggar dua prinsip seleksi manifesto secara literal** — (a) §5 "bukan kombinasi transformer + X" (v4 = SIGReg di atas BERT, sebuah transformer), dan (b) §5 "hindari GLUE/retrieval — home turf transformer" (eval utama kita retrieval).

Posisi yang diambil (bisa direvisi):
- v4 **bukan bet paradigma** manifesto — v4 adalah **deliverable jangka-pendek** di horizon "1-2 tahun: arXiv note empiris defensible" (§5 tabel), sekaligus **kalibrasi pipeline autoresearch** + validasi bahwa alat dari paradigma non-transformer (SIGReg/distribution-matching dari lineage EBM→JEPA→LeJEPA) membawa nilai nyata di luar vision. Yang diuji bukan "transformer lebih baik", melainkan "regularizer principled dari kubu LeCun menyelesaikan masalah yang komunitas transformer tambal dengan heuristik (BERT-flow, whitening)".
- Bet paradigma manifesto (§4: EBM, Hopfield, predictive coding, JEPA murni, dst.) **tetap open** dan tidak tergantikan oleh v4. Kalau v4 selesai sebagai arXiv note, kembali ke seleksi paradigma §4.
- Kill-switch lokal untuk v4: kalau uji isolasi kausal / baseline post-hoc menunjukkan efek SIGReg bisa ditiru centering gratis, v4 ditutup jujur sebagai negative result dan pindah ke bet §4. **Hasil uji (2026-06-10): dua-duanya LOLOS** — λ=0 memberi nol gain retrieval, centering gratis tidak meniru efeknya. v4 lanjut, dengan baseline transductive-whitening sebagai lawan berikutnya.

## Riwayat revisi

- **v0-v2 (2026-04-23 early-mid)**: pre-consultation drafts.
- **v3 (2026-04-23 late)**: from-scratch LeJEPA-Text = "data2vec minus heuristics plus SIGReg". Post-DeepSeek consult.
- **v4 (2026-04-23)**: **PIVOT**. Post-training Spherical-SIGReg on pretrained base per Gemini Q7. Avoid Beta-CF derivation via Euclidean training. Pool-level SIGReg. Large-early-λ schedule. Attack Gao 2019 anisotropy directly. More compute-feasible + theoretically stronger contribution.
- **v4 validated (2026-04-23, run 1-9)**: prototype works; beberapa pilihan desain v4 terbantah empiris (lihat coretan ~~...~~ di atas): token-level OK, λ=0.1 konstan, stop-grad pada pred target perlu.
- **v4.1 (2026-06-10, this)**: sinkronisasi dokumen dengan realita empiris; tambah seksi "Posisi terhadap manifesto"; uji isolasi kausal (run 10) + baseline post-hoc LOLOS — klaim dipertajam jadi "kausal, bukan artefak mean-shift, transfer lintas domain"; komitmen baru #5 (post-hoc-baseline discipline); ancaman baru: transductive whitening.
