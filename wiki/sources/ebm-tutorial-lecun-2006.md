---
type: source
created: 2026-04-23
updated: 2026-04-23
sources: [lecun-2022-path-ami]
tags: [ebm, loss-function, tutorial, theory, foundation]
authors: [Yann LeCun, Sumit Chopra, Raia Hadsell, Marc'Aurelio Ranzato, Fu Jie Huang]
year: 2006
venue: NYU/Courant tech report; chapter di Bakir et al. (eds.) "Predicting Structured Data", MIT Press 2006
url: http://yann.lecun.com/exdb/publis/pdf/lecun-06.pdf
status: ingested-partial (pp. 1-16 konten + references; pp. 17-53 tidak termuat di PDF lokal — perlu re-download versi lengkap)
---

# LeCun et al. 2006 — A Tutorial on Energy-Based Learning

## Ringkasan

Tutorial panjang (~60 halaman versi lengkap) yang jadi **pondasi teoretis** untuk semua framework energy-based di riset LeCun modern, termasuk JEPA. Klaim inti: **learning = shaping an energy surface**. Probabilistik (Gibbs/Boltzmann/NLL) adalah *special case* framework energy-based, bukan sebaliknya.

Tutorial ini men-sistematisasi:
1. **Definisi formal EBM** = arsitektur + inference + loss + learning algorithm, 4 komponen yang harus didesain bersama.
2. **Taksonomi loss function** + klasifikasi "good" vs "bad" berbasis push-down correct DAN push-up incorrect.
3. **Good loss conditions** formal (Section 5 — tidak termuat di ekstrak lokal).
4. **Taksonomi arsitektur canonical**: regression, binary, multi-class, implicit regression (Siamese), LV-EBM, factor graph EBM, GTN.
5. **Hubungan dengan probabilistic ML** — NLL sebagai pilihan loss, bukan *the* loss.

## Posisi historis

- **2006**, pre-deep-learning-boom. Konteks: SVM, CRF, max-margin Markov, HMM-NN hybrids. Tutorial ini **menyatukan** berbagai tradisi discriminative learning di bawah satu framework.
- Ditulis saat LeCun "keluar" dari neural winter — banyak rujukan ke era 1990-an (LVQ2, MCE, MMI, Driancourt-Bottou) yang sekarang jarang dibaca tapi *masih relevan*.
- Paper ini = **referensi standar** yang dipakai LeCun 2022 AMI sebagai "teori dasar EBM". Bahasa "low energy = compatible", formulasi $F_w(x,y)$, klasifikasi contrastive vs regularized — semua berakar di sini.

## Framework EBM formal (Section 1)

### Variabel & energy function
- Dua set variabel: $X$ (observed, e.g. pixel), $Y$ (to predict, e.g. label). Set $\mathcal{Y}$ bisa diskrit/kontinu/high-dim.
- **Energy function** $E(Y, X): \mathcal{Y} \times \mathcal{X} \to \mathbb{R}$. Konvensi: *low* energy = compatible.

### Inference
$$Y^* = \arg\min_{Y \in \mathcal{Y}} E(Y, X)$$

Pilihan algoritma tergantung $\mathcal{Y}$: brute-force, gradient descent, dynamic programming (Viterbi, A*), sum-product/belief propagation, LP/QP/graph-cuts, MCMC/variational.

> **Key insight**: inference = optimization problem yang dipilih sesuai geometri masalah — tidak harus probabilistic sampling. Ini pemisah filosofis dari Bayesian ML.

### Pertanyaan yang EBM bisa jawab (Section 1.2)
1. **Prediction** — single best $Y$.
2. **Ranking** — $Y_1$ lebih compatible dari $Y_2$?
3. **Detection** — threshold $E(Y,X)$.
4. **Conditional density estimation** — butuh normalisasi Gibbs.

**Untuk task 1-3, normalisasi tidak perlu.** Ini sumber fleksibilitas EBM — skip partition function kalau downstream tidak butuh.

### Decision-making vs probabilistic (Section 1.3)
Kalau butuh probabilitas kalibrasi, convert ke Gibbs:
$$P(Y|X) = \frac{e^{-\beta E(Y,X)}}{\int e^{-\beta E(y,X)} dy}$$
Sering intractable. **Punchline LeCun**: "probabilistic modeling comes with a high price, and should be avoided when the application does not require it." Argumen JEPA "no normalization" = prinsip 20-tahun, bukan adhockery.

## Energy-based training (Section 2)

Empat komponen:
1. Arsitektur $E(W, Y, X)$.
2. Inference algorithm.
3. Loss function $\mathcal{L}(W, \mathcal{S})$.
4. Learning algorithm.

**Mismatch antar komponen = akar kegagalan EBM.** Misal arsitektur prone-to-collapse + loss tanpa pull-up.

### Intuisi desain loss — push down / push up

Tiga titik referensi per sampel:
- $Y^i$ — correct answer.
- $Y^{*i}$ — model's argmin saat ini.
- $\bar{Y}^i$ — **most offending incorrect answer** = $\arg\min_{Y \neq Y^i} E$.

Loss "well-behaved" harus:
- **Push down** $E(W, Y^i, X^i)$.
- **Pull up** $E(W, \bar{Y}^i, X^i)$.

Loss hanya push-down → risiko **collapsed solution**. Ini akar teoretis masalah collapse JEPA/SSL.

## Taksonomi loss function (Section 2.2)

Tutorial formulasikan 8 loss canonical. Ringkasan:

| Loss | Pull-up | Margin | Partition? | Verdict |
|---|---|---|---|---|
| Energy | ✗ | - | ✗ | Bad (kecuali arsitektur auto-contrastive) |
| Perceptron | model's best | 0 | ✗ | Meh — no margin |
| Hinge (SVM) | offending | finite | ✗ | Good |
| Log | offending | ∞ soft | ✗ | Good |
| LVQ2 | offending | 0 | ✗ | OK (robust, non-convex) |
| MCE | offending | 0 | ✗ | OK (robust, non-convex) |
| Square-square | offending | finite | ✗ | Good (butuh $E \geq 0$) |
| Square-exp | offending | ∞ | ✗ | Good |
| NLL | all weighted | ∞ | ✓ | Good but expensive |
| MEE | all weighted | - | ✓ | OK |

Formula lengkap & diskusi: [Loss Function Taxonomy](../concepts/contrastive-loss-taxonomy.md).

### NLL (catatan khusus)
$$L_{\text{nll}} = E(W, Y^i, X^i) + \frac{1}{\beta}\log\int e^{-\beta E(W,y,X^i)} dy$$

Gradient pull-up **semua** answer weighted oleh $P(Y|X, W)$ model. Aliases: cross-entropy, MMI, discriminative forward training. Limit $\beta \to \infty$ → perceptron loss. $|\mathcal{Y}|=2$ → log loss.

## Good loss conditions (Section 5 — tidak termuat ekstrak lokal)

Section 5 tutorial (pp. ~22-30) men-state **sufficient conditions** untuk loss well-behaved. Rangkuman dari triangulasi:
- Harus ada margin $m > 0$ (eksplisit atau implisit via NLL partition).
- Gradient loss punya komponen negatif di $E(W,Y^i,X^i)$ dan positif di $E(W,\bar{Y}^i,X^i)$ di region "gap < m".
- Kompatibilitas arsitektur+loss: joint-embedding / LV-EBM **wajib** pull-up eksplisit atau volume regularizer.

> Implikasi untuk JEPA: encoder-based (Siamese family) adalah joint-embedding → **harus** pakai loss dengan pull-up atau regularizer. Naked prediction loss akan collapse — ini akar teoretis masalah collapse di JEPA/VICReg/SimSiam/BYOL.

## Taksonomi arsitektur (Section 3 awal + 4, 6, 7)

Tujuh arsitektur canonical. Detail → [EBM Architectures](../concepts/ebm-architectures.md).

1. **Regressor** — $E = \|Y - G_W(X)\|^2$. Auto-contrastive.
2. **Binary classifier** — $E = -Y \cdot G_W(X)$.
3. **Multiclass** — $E$ select scalar output argmax.
4. **Implicit regression / Siamese** (Bromley 1993, Chopra 2005 face verif, Hadsell 2006 DrLIM) — dua encoder shared weights, $E = \|G(Y_1) - G(Y_2)\|$. **→ Leluhur langsung JEPA.**
5. **LV-EBM** — $F_W = \min_z E(W, Z, Y, X)$. **→ Leluhur langsung latent-augmented JEPA.**
6. **Factor graph EBM** — sum of factors, inference via belief propagation/Viterbi. Menyatukan CRF, max-margin Markov, HMM-NN, GTN.
7. **Graph Transformer Networks** — hierarchical structured sequence modeling. **Relasi konseptual ke H-JEPA.**

## Koneksi ke probabilistic ML (Section 8 — tidak termuat ekstrak lokal)

Hubungan: NLL $\beta \to \infty$ = perceptron. Normalisasi Gibbs opsional. CRF/max-margin/MMI di-rekonstruksi sebagai EBM. Contrastive divergence = approximate NLL via MCMC. Risk/empirical risk Vapnik = generic framework.

> **Punchline sentral**: probabilistic methods = EBM + normalization constraint + specific loss (NLL). EBM strictly more general.

## Relevansi untuk riset JEPA modern

1. **Vocabulary JEPA = vocabulary tutorial 2006**. "Energy function", "push-down/pull-up", "collapse", "latent-variable EBM" — semua standardized 20 tahun lalu.
2. **Argumen anti-probabilistik sudah formal di 2006**, bukan 2022.
3. **JEPA joint-embedding = Siamese (#4) + LV-EBM (#5) fused**. Formula JEPA $F_w(x,y) = \min_z D(s_y, \text{Pred}(s_x, z))$ adalah instansi persis.
4. **VICReg / Barlow Twins = regularized method** — kategori yang belum diberi nama di 2006 tapi konsepnya diantisipasi (Teh 2003 sparse overcomplete di references).
5. **Taksonomi loss tutorial = checklist desain loss SSL baru**. Saat desain loss JEPA: apakah ini "energy loss" (bad), "margin-based" (good, butuh contrastive), "NLL-like" (good, butuh partition), atau "volume regularizer" (baru, butuh extension)?
6. **Loss "forgotten" yang layak revisit**:
   - **Square-exponential**: infinite margin dengan exp decay (Chopra 2005, Osadchy 2005). Under-explored di SSL modern.
   - **LVQ2**: robust ke outlier via saturasi. Berguna untuk noisy web-scale.
   - **MEE**: additive form NLL, under-explored.
7. **Koneksi NLP sepi**: $\mathcal{Y}$ = kalimat (Fig 2d-e tutorial). Text generation = NLL + autoregressive — pilihan spesifik. Arsitektur 4 (Siamese) + 5 (LV-EBM) + 6 (factor graph) **hampir tidak diuji untuk text**. JEPA-text = arsitektur 4+5 diimplementasikan untuk sequence. **Ruang kosong.**

## Catatan ingest (transparency)

PDF lokal `ebm-tutorial-lecun-2006.pdf` memuat **pp. 1-16 konten + pp. 54-59 references** (total 22 halaman fisik). Bagian berikut **tidak termuat**:
- Section 3 detail arsitektur (pp. 17-21).
- Section 4 LV-EBM formal (pp. 21-25).
- Section 5 good loss condition theorems formal (pp. 25-30).
- Section 6 factor graphs (pp. 30-38).
- Section 7 structured prediction (pp. 38-47).
- Section 8 probabilistic connection (pp. 47-53).

Draft ini triangulasi dengan abstract, section outline, references, dan paper turunan (Chopra 2005, Hadsell 2006, LeCun 2022). Perlu re-download versi lengkap dari yann.lecun.com untuk verify theorem exact dan detail arsitektur.

## Lihat juga

- [LeCun 2022 AMI](lecun-2022-path-ami.md) — repack argumen EBM dalam konteks AMI blueprint.
- [Energy-Based Models](../concepts/energy-based-models.md)
- [Loss Function Taxonomy](../concepts/contrastive-loss-taxonomy.md)
- [EBM Architectures](../concepts/ebm-architectures.md)
- [Collapse](../concepts/collapse.md)
- [Yann LeCun](../entities/yann-lecun.md)
