---
type: concept
created: 2026-06-11
status: temuan internal (spectral surgery 2026-06-11), belum dipublikasikan
---

# Retrievability Spectrum — apa yang membuat embedding retrievable

**TLDR:** Retrieval dengan cosine pada encoder MLM beku gagal bukan karena "anisotropi", melainkan karena beberapa arah variansi dominan (top PC in-domain) adalah **sumbu cluster/genre yang reliabel tapi anti-diskriminatif**: pasangan gold setuju di sana (ρ≈0.94), tapi hard negative se-cluster setuju *lebih kuat* (margin negatif), dan dominasi variansinya menenggelamkan arah mid-spectrum tempat diskriminasi hidup. Perlakuan optimal bergantung task; sumbu-sumbunya korpus-spesifik.

## Klaim inti (bukti: log 2026-06-11, `experiments/spectral_*.tsv`)

1. **Fenomena kecil, bukan global**: di STS-B, membuang 16/768 arah PC in-domain = seluruh gain whitening (+10.2pp R@1). Bukan "spektrum harus rata"; cukup dominasi head hilang.
2. **Anatomi arah dominan** (instrumen: ρ reliabilitas pasangan, margin hard-negative, rasio between-cluster k-means):
   - PC0: ρ=0.94 (paling reliabel), margin **-0.17** (anti-diskriminatif), between-cluster 0.90 (sumbu genre).
   - Mid-spectrum (PC16-255): margin +0.48, between-cluster 0.025 — di sinilah diskriminasi.
   - Replikasi DistilBERT: pola identik.
3. **Task menentukan perlakuan head**:
   - Confusables se-cluster (paraphrase mining / STS-B): **buang** head → ABTT-16 = whitening.
   - Kandidat lintas-cluster (corpus retrieval / SciFact): head membawa sinyal topik — **jangan buang** (ABTT merusak), **ratakan**: softwhiten σ^-0.75 = 0.341 nDCG@10 > full whitening 0.304.
   - Ini menjelaskan hasil whitening/isotropi yang kontradiktif antar benchmark di literatur.
4. **Korpus-spesifik, bukan universal**: subspace head antar korpus hampir ortogonal (ratio 0.03); stats silang domain nihil/merusak (disosiasi ganda); ablasi koordinat (rogue dims Timkey) nihil. Sumbu beracun = sumbu dominan *milik domain eval*.
5. **Anisotropi adalah gejala, bukan penyakit**: cos_random di eval set ≈ proxy dominasi head in-domain — berkorelasi rank dengan retrieval tapi salah kalibrasi (transform "isotropik sempurna" span R@1 0.70–0.82) dan menyesatkan preskripsi (whitening transfer, post-training distribution matching, perbaikan global).

## Koreksi terhadap literatur

- **Gao 2019 / Ethayarajh 2019 ("representation degeneration / anisotropy")**: atribusi salah level — masalahnya bukan bentuk global distribusi melainkan ~2% arah; dan arah itu *bukan* degenerasi (ρ tertinggi!), melainkan struktur data kasar yang salah tugas.
- **Mu & Viswanath 2018 (ABTT)**: benar secara operasional di similarity, tapi mekanismenya bukan "common dominant = non-informative" — arah itu informatif (reliabel) namun anti-diskriminatif relatif confusable set; dan resepnya berbalik arah di corpus retrieval (ABTT merusak SciFact).
- **Timkey & van Schijndel 2021 (rogue dimensions)**: di level kalimat mean-pooled, fenomena hidup di basis PCA in-domain, bukan koordinat (ablasi koordinat nihil; overlap koordinat antar korpus 2/16).
- **BERT-flow / whitening (Su et al. 2021)**: full whitening suboptimal — σ^-0.75 lebih baik di 2 dari 3 setting (over-amplifikasi tail noisy); dan whitening lintas domain berbahaya karena ekor spektrum korpus-spesifik.

## Reinterpretasi thesis v4 (SIGReg post-training)

SIGReg = aproksimasi lossy & mahal dari realokasi spektral yang gratis post-hoc: ckpt run9 menekan persis subspace head baseline (variansi top-16 PC: 45%→16%), hasil ≈ ABTT-8 gratis, masih di bawah whitening murni, dan merusak OOD permanen ([[gaussian-regularization]], log 2026-06-10). Paradoks eff_rank terjawab: artefak domain pengukuran (eff_rank naik di STS-B, turun di wikitext val).

## Update 2026-06-11 sore — contrastive training = learned spectral reallocation (#9 TERJAWAB)

Empat prediksi terkonfirmasi pada all-MiniLM-L6-v2 + all-mpnet-base-v2: margin head ≥ 0 (vs BERT -0.17); dominasi top-16 turun 45%→24-29%; post-hoc tidak memberi gain lagi (SciFact malah rusak); ρ dan between-cluster head TETAP tinggi → training men-deweight sumbu cluster sampai berhenti beracun **tanpa membuang informasinya** (reallocation, bukan removal). Prinsip umum: **kualitas retrieval = keselarasan alokasi variansi dengan profil margin diskriminatif lintas spektrum**; MLM salah alokasi, post-hoc memperbaiki in-domain, contrastive mempelajarinya secara general. Status: terkonfirmasi 4 encoder × 2 task; korelasional terhadap "kenapa SBERT bekerja" (intervensi kausal = open question #12).

## Open problems yang dibuka

- Prediktor skalar lintas-basis untuk efek transform (versi first-order gagal, Spearman -0.58 cross-family) — butuh memodelkan perubahan covariance eval di bawah transform.
- **#12 — dekomposisi gap contrastive (TERJAWAB SEBAGIAN 2026-06-11 malam)**: W linear di atas BERT beku + 1.1K pasangan gold STS-B = R@1 0.8409 (**81% gap BERT→MiniLM tertutup**; fitur sudah ada, alokasi yang dipelajari) dan OOD-neutral meski cond(W)=5.5e4 (vs SIGReg weight-training -8.9pp — keamanan struktural fitur beku). Pasangan generik wikitext-span GAGAL (≈ shuffled control) → **kualitas pasangan (struktur confusable) = binding constraint, bukan kapasitas linear**. Sisa: #13 gap corpus-retrieval (SciFact 0.341 vs 0.647).
- Versi unsupervised dari margin spectrum (hard negative tanpa label).
- Hubungan formal dengan CCA/probabilistic CCA (ρ-weighted whitening ≈ diagonal CCA; empiris setara whitening, tidak lebih baik).

## Posisi terhadap manifesto

Ini deliverable horizon 1-2 thn (arXiv note defensible: falsifikasi v4 + mekanisme + preskripsi), BUKAN bet paradigma §4. Benang "apa yang membuat embedding retrievable" kini berstatus TERJAWAB pada level mekanisme deskriptif; pertanyaan generatifnya ("representasi seperti apa yang menata sumbu dominannya agar selaras task") tetap hidup dan bisa menjadi jembatan ke seleksi paradigma.
