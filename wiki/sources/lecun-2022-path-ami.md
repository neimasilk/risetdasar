---
type: source
created: 2026-04-23
updated: 2026-04-23
sources: []
tags: [world-model, jepa, ebm, ssl, h-jepa, position-paper]
authors: [Yann LeCun]
year: 2022
venue: OpenReview (position paper)
url: https://openreview.net/pdf?id=BZ5a1r-kVsf
status: ingested-survey (pages 1-40 dari ~60; appendix belum)
---

# LeCun 2022 — A Path Towards Autonomous Machine Intelligence

## Ringkasan

Paper ini adalah **position paper** — bukan paper eksperimental. LeCun mengusulkan blueprint lengkap dari arsitektur "AMI" (Autonomous Machine Intelligence) yang merupakan alternatif terhadap paradigma LLM/RL mainstream. Intinya: agent cerdas harus punya **world model** yang dilatih secara self-supervised dari observasi, dan menggunakan world model itu untuk planning (Mode-2) + mendistilasinya ke policy reaktif (Mode-1). Kontribusi utama paper ini adalah **JEPA** (Joint-Embedding Predictive Architecture) — sebuah arsitektur non-generative untuk world model — dan **H-JEPA** untuk prediksi/planning hierarkis.

Ini paper pondasi yang set vocabulary seluruh riset LeCun/JEPA/AMI sesudahnya. Terminologinya (world model, configurator, perception, actor, cost, Mode-1/Mode-2, JEPA, H-JEPA, collapse, regularized methods) dipakai di paper-paper turunannya.

## Konteks & motivasi

LeCun membuka dengan tiga tantangan fundamental:
1. Bagaimana mesin bisa belajar representasi dunia + prediksi + aksi **largely by observation**?
2. Bagaimana reasoning + planning bisa dibuat kompatibel dengan gradient-based learning (tidak pakai simbol keras)?
3. Bagaimana representasi persept + rencana aksi bisa dibangun hierarkis di berbagai level abstraksi & skala waktu?

Motivasinya adalah gap sample-efficiency hewan/manusia vs ML modern. Remaja belajar nyetir dalam ~20 jam, anak belajar bahasa dengan paparan kecil — sistem ML butuh jutaan trial. Jawaban LeCun: mereka punya **world model** internal yang terbangun dari observasi (bukan interaksi), dan itulah substrat "common sense".

## Arsitektur kognitif (Section 3)

Enam modul, semua differentiable:

1. **Configurator** — controller eksekutif. Mengatur parameter modul lain berdasarkan task saat ini. Analog seperti prefrontal cortex yang prime modul-modul lain untuk tugas tertentu.
2. **Perception** — estimasi state dunia dari sensor. Bisa hierarkis (multi-level abstraction). Di-prime oleh configurator.
3. **World Model** — inti arsitektur. Prediksi state dunia masa depan sebagai fungsi dari state saat ini + aksi yang diimajinasikan. Harus bisa merepresentasikan **multiple plausible predictions** (dunia stokastik).
4. **Cost** — scalar "energy" yang diminimalkan agent. Terdiri dari:
   - **Intrinsic Cost (IC)** — hard-wired, non-trainable. Pain/pleasure/hunger/curiosity. "Amygdala".
   - **Trainable Critic (TC)** — trainable, memprediksi future intrinsic energy. Dilatih dari short-term memory.
5. **Short-term memory** — associative memory (key-value, mirip Key-Value Memory Networks). Peran seperti hippocampus — nyimpan state, predicted states, dan intrinsic costs untuk retraining critic.
6. **Actor** — proposal aksi. Via planning (Mode-2) atau policy reaktif (Mode-1).

**Insight arsitektural:** LeCun membuat semua modul differentiable supaya reasoning = inference via gradient minimization. Ini jembatan antara deep learning (gradient) dan model-based RL / optimal control (planning).

## Mode-1 vs Mode-2 (Section 3.1)

Analogi Kahneman System 1 / System 2:
- **Mode-1**: reaktif. Percept → perception → policy module → action. Tidak pakai world model. Cepat, murah, bisa di-distill dari Mode-2.
- **Mode-2**: deliberate planning. Actor propose action sequence → world model simulate → cost evaluate → iterate via gradient/search → execute → store ke short-term memory. Model-predictive control dengan receding horizon.

**Transisi Mode-2 → Mode-1**: setelah Mode-2 menemukan policy yang baik berulang kali, policy module di-train untuk mimic output Mode-2. Ini mekanisme "amortized inference" — learning new skills.

## Self-Supervised Learning & EBM framing (Section 4)

Paper ini mendefinisikan SSL sebagai: "train sistem untuk tell us if various parts of its input are consistent with each other." Konkretnya, diberi $x$ (observed) dan $y$ (possibly-unobserved), belajar apakah $y$ compatible dengan $x$.

**Poin krusial:** LeCun menolak paradigma generative. Alasan: untuk banyak domain (misal video), memprediksi setiap detail pixel $y$ tidak mungkin — ada multi-modalitas tak-terbatas. Maka rumusan SSL yang tepat adalah **Energy-Based Model (EBM)**: scalar $F_w(x,y)$ yang rendah ketika $x,y$ compatible, tinggi ketika tidak. Inference = minimization, bukan prediction.

EBM boleh (tidak wajib) diinterpretasikan probabilistik. LeCun secara eksplisit **meninggalkan interpretasi probabilistik** sebagai framing fundamental — energy-nya yang primer.

### Collapse — masalah sentral

Paper ini membuat taksonomi arsitektur dan kapasitasnya untuk collapse (Figure 10):
- (a) **Deterministic predictive/regression** — tidak collapse, tapi tidak bisa representasi multi-modal.
- (b) **Generative latent-variable** — collapse jika latent $z$ punya terlalu banyak kapasitas informasi (bisa "copy" $y$).
- (c) **Auto-encoder** — collapse jika $s_y$ punya kapasitas info yang cukup untuk jadi identitas.
- (d) **Joint Embedding** — collapse jika encoder output konstan ($s_x = s_y = $ const).

Semua arsitektur yang useful punya risiko collapse — ini masalah sentral yang harus diatasi by design.

### Contrastive vs Regularized methods

LeCun argumen keras: **contrastive methods adalah jalan buntu di dimensi tinggi.** Jumlah sampel kontrastif yang dibutuhkan tumbuh eksponensial dengan dimensi $y$. InfoNCE, MoCo, SimCLR, GAN, DAE, MAE semua masuk keluarga ini. 

**Regularized methods** lebih menjanjikan: push down energy sampel training + regularizer yang meminimalkan **volume ruang $y$ yang menerima energy rendah**. Energy landscape "shrink-wrap" region data density. Contoh: sparse coding, VICReg, Barlow Twins.

## JEPA (Section 4.4) — **kontribusi sentral**

**Joint-Embedding Predictive Architecture:**

```
x → Enc_x → s_x ─┐
                 ├─→ Pred(s_x, z) → s̃_y ─┐
z (latent) ──────┘                        ├─→ D(s_y, s̃_y) = energy
                                y → Enc_y → s_y ─┘
```

Kunci: **JEPA predicts di representation space**, bukan di input space. Tidak generative. Encoder $Enc_y$ bebas membuang detail irrelevant dari $y$.

Energy:
$$E_w(x,y,z) = D(s_y, \text{Pred}(s_x, z))$$
$$F_w(x,y) = \min_{z \in \mathcal{Z}} E_w(x,y,z)$$

**Dua cara handle multi-modalitas:**
1. **Encoder invariance** — $Enc_y$ punya invarian properties, banyak $y$ map ke $s_y$ yang sama.
2. **Latent variable $z$** — predictor pakai $z$ untuk nangkap info yang nggak ada di $x$. $z$ harus diregularisasi (jangan over-capacity).

### Training JEPA non-contrastive (Section 4.5)

Empat kriteria (Figure 13):
1. Maximize info $s_x$ tentang $x$.
2. Maximize info $s_y$ tentang $y$.
3. Make $s_y$ mudah diprediksi dari $s_x$.
4. Minimize info content latent $z$.

Kriteria 1,2,4 cegah collapse. Kriteria 3 = prediction loss.

**VICReg** sebagai instansiasi konkret — pakai variance + covariance loss untuk keep $s_x, s_y$ informative. Variance: setiap komponen punya std ≥ threshold. Covariance: komponen pair-wise didorong decorrelated.

VICReg = **dimension-contrastive** (atas komponen), bukan sample-contrastive.

## H-JEPA (Section 4.6-4.7)

JEPA di-stack. Level bawah prediksi pendek + detail. Level atas prediksi panjang + abstrak. Training bisa level-wise atau joint.

**Hierarchical planning (Section 4.7):** 
- High-level actor menginfer action di level atas untuk minimize top-level cost.
- "Action" di level atas = subgoal/target untuk level bawah.
- Level bawah infer aksi konkrit untuk memenuhi subgoal.
- Greedy top-down ATAU joint optimization lintas level.

Inspirasi dari classical control theory (servomechanism): action level atas = target state level bawah.

## Handling uncertainty (Section 4.8)

Enam sumber uncertainty (aleatoric × epistemic). Strategi: push stokastisitas ke latent variable $z$, sample dari distribusinya (parametrized oleh regularizer, bisa prior-nya juga dikonfigurasi oleh configurator). Multiple trajectories → pilih yang minimize average cost atau risk-adjusted cost.

## Bab lain yang di-skim

- Section 4.9: State dunia di short-term memory via key-value; update sparse (kalau agent mindahin botol, hanya state botol+ruangan yang update).
- Section 4.10: Lima mode information gathering — passive observation, active foveation, passive agency, active egomotion, active agency. Pertanyaan terbuka: berapa banyak bisa dipelajari dari passive obs?
- Section 5: Actor module = gradient-based atau search (MCTS, beam) untuk Mode-2; policy net dilatih dari Mode-2 trajectories.
- Section 6: Configurator = transformer blocks yang di-prime dengan extra input tokens untuk modulate attention circuits.
- Section 7: Related work — connect dengan Dyna (Sutton 1991), MPC, world-model RL (Ha & Schmidhuber, Hafner Dreamer), CPC, VAE, VQ-VAE.

## Klaim utama yang saya highlight

1. **LLM/autoregressive tidak cukup** untuk AMI karena: (a) nggak punya world model real, (b) nggak bisa planning di skala waktu panjang, (c) generative = boros prediksi detail yang irrelevant.
2. **JEPA > generative architectures** untuk learning world models karena JEPA boleh buang detail irrelevant — generative models terpaksa predict semua.
3. **Non-contrastive regularized methods > contrastive** untuk EBM training di dimensi tinggi.
4. **Hierarchy is essential** untuk planning yang masuk akal di skala waktu beragam.
5. **Cost module adalah driver behavior** — intrinsic cost hard-wired (safety/drives), trainable critic belajar anticipate long-term outcomes.

## Kritik / keterbatasan (pengamatan saya, bukan dari paper)

- **Paper ini position paper, bukan eksperimental.** Semua arsitektur disketsakan; instansiasi konkret & hasil empiris baru muncul di paper-paper turunannya (I-JEPA, V-JEPA, LeWM).
- **Konfigurator + intrinsic cost modules masih vague.** "Transformer dengan extra tokens" adalah handwave.
- **Klaim keunggulan non-contrastive over contrastive** berbasis argumen dimensionality — belum dibuktikan empirically di-domain-domain beragam di paper ini.
- **Text / NLP tidak dibahas.** Semua contoh: video, gambar, robot. Ada satu-dua kalimat soal text, tapi JEPA-style untuk bahasa tidak dielaborasi. Ini gap yang menarik untuk bidang user.
- **Latent variable regularization** adalah achilles heel — paper menyebut 4 kelas (quantization, rank minimization, sparsification, VAE noise) tapi tidak jelas mana yang paling fundamental.

## Relevansi untuk thesis kita

Paper ini set framework — hampir semua istilah di wiki kita (world model, JEPA, collapse, energy, VICReg) ter-anchor di sini. Tapi LeCun hanya inspirasi awal:
- **Titik yang layak ditantang**: klaim "non-contrastive > contrastive selalu" — ini argumen yang bisa/harus diuji di domain baru.
- **Titik yang bisa di-pivot**: JEPA untuk **text**. LeCun hampir tidak membahasnya. Bidang user (NLP) + framework ini = ruang kosong yang menarik.
- **Titik yang menggoda**: **H-JEPA + language**. Kalau hierarki abstraksi = subgoal planning, bahasa sebagai medium subgoal bisa jadi jembatan antara LLM dan JEPA.

Lihat juga:
- [JEPA](../concepts/jepa.md)
- [Energy-Based Models](../concepts/energy-based-models.md)
- [Representation Collapse](../concepts/collapse.md)
- [World Model](../concepts/world-model.md)
- [Mode-1 vs Mode-2](../concepts/mode-1-mode-2.md)
- [Hierarchical JEPA](../concepts/hierarchical-jepa.md)
- [VICReg](../concepts/vicreg.md)
- [Yann LeCun](../entities/yann-lecun.md)
