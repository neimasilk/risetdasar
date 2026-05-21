---
type: source
created: 2026-04-23
updated: 2026-04-23
sources: [lecun-2022-path-ami, i-jepa]
tags: [jepa, llm, nlp, fine-tuning, parasitic]
authors: [Hai Huang, Yann LeCun, Randall Balestriero]
year: 2025
venue: arXiv (Atlassian + NYU + Brown)
url: https://arxiv.org/abs/2509.14252
code: https://github.com/rbalestr-lab/llm-jepa
status: ingested-full (pp. 1-15)
---

# LLM-JEPA — Large Language Models Meet Joint Embedding Predictive Architectures

## Ringkasan

**Paper kritis untuk thesis kita** — ini **pertama kali JEPA diaplikasikan ke LLM/text**. Tapi perhatikan: **LLM-JEPA tidak menggantikan NTP (next-token prediction), hanya augment**. Loss total:

$$\mathcal{L}_{\text{LLM-JEPA}} = \mathcal{L}_{\text{NTP}} + \lambda \cdot d(\text{Pred}(\text{Enc}(\text{Text})), \text{Enc}(\text{Code}))$$

Kuncinya: butuh dataset yang punya **two views naturally** (Text↔Code pairs seperti NL→regex, NL→SQL, atau paraphrase pairs). Tanpa two-view structure, LLM-JEPA tidak bisa jalan — **paper eksplisit menyebut "data augmentation untuk text" sebagai future work**.

Hasil: outperform standard fine-tuning across 4 model family × 4 dataset, resistan overfitting, bekerja di LoRA dan full fine-tuning. Tapi **bukan solusi JEPA yang sebenarnya untuk LLM** — masih parasit ke objective autoregressive.

## Kontribusi utama

1. **Novel JEPA objective untuk LLM**: implementasi pertama yang benar-benar pakai JEPA di embedding space untuk teks dengan maintain generative capabilities.
2. **Tied-weights predictor**: leverage self-attention LLM + appending $k \in \{0, \ldots, K\}$ [PRED] tokens untuk define $\text{Pred}(\text{Enc}(\cdot))$. Tidak butuh arsitektur baru.
3. **Custom attention mask**: block-causal mask yang memungkinkan compute 2 view embeddings dalam single/dual forward pass.
4. **Empirical validation luas**: Llama-3.2-1B, Gemma-2-2B, OpenELM-1_1B, OLMo-2-0425-1B, Qwen3-1.7B, DeepSeek-R1-Distill-Qwen-1.5B. Dataset: NL-RX-SYNTH, NL-RX-TURK, Spider (text-to-SQL), GSM8K, NQ-Open, HellaSwag, RottenTomatoes.
5. **Resistan overfitting**: standard fine-tuning overfit di epoch 3-6; LLM-JEPA tetap improve.
6. **LoRA compatible**: gain konsisten di LoRA rank 32-512 + full. LoRA-512 + LLM-JEPA = 72.4% (vs full fine-tune $\mathcal{L}_{\text{LLM}}$ = 57.3%).
7. **Loss dropout**: random drop JEPA-loss di ~50-75% batch → compute saving tanpa sacrifice accuracy.

## Arsitektur & training

### Encoder
$$\text{Enc}(\text{seq}) = \text{hidden\_state}(\text{last token, last layer})$$

Standard LLM probing. Text dan Code di-pack ke single context window dengan **attention mask** block-causal yang mencegah mereka reference satu sama lain.

### Predictor (tied weights)
Append $k$ [PRED] token ke input. Jalankan forward. Ambil hidden_state dari last [PRED] token:
$$\text{Pred}(\text{Enc}(\text{Text})) = \text{hidden\_state at last PRED token}$$

$k=0$ → $\text{Pred}(x) = x$ (trivial identity). $k \in \{1, 2, 3, 4\}$ → non-trivial transformation via self-attention.

### Metric
Cosine similarity (bukan L2) — diadopsi dari vision JEPA practice.

### Loss
$$\mathcal{L}_{\text{LLM-JEPA}} = \sum_{\ell=2}^L \mathcal{L}_{\text{NTP}}(\text{Text}_{1:\ell-1}, \text{Text}_\ell) + \lambda \cdot d(\text{Pred}(\text{Enc}(\text{Text})), \text{Enc}(\text{Code}))$$

$\lambda \in \{0.5, 1, 2, 4\}$ tunable. $\lambda$ sampai 1024 masih gain di beberapa task.

## Temuan kunci

### 1. NTP tidak implicitly minimize JEPA (Fig 3)
Train with $\mathcal{L}_{\text{LLM}}$ only → $\mathcal{L}_{\text{JEPA}}$ stay constant. Training LLM-JEPA bersama → $\mathcal{L}_{\text{JEPA}}$ turun drastis. **Bukti bahwa JEPA term adalah signal orthogonal**, tidak redundan dengan NTP.

### 2. Accuracy gap signifikan
NL-RX-SYNTH Llama-3.2-1B: $\mathcal{L}_{\text{LLM}}$ = 51.95% vs $\mathcal{L}_{\text{LLM-JEPA}}$ = 71.10%. Gap +19.15%. Serupa di semua dataset × model.

### 3. Resistensi overfitting (Figure 1 right)
Standard fine-tuning peak di epoch 3-4 lalu turun. LLM-JEPA terus naik sampai epoch 6.

### 4. Struktur representasi kaya (Figure 4)
t-SNE post-LLM-JEPA menunjukkan struktur yang jelas antara Text/Code; standard fine-tuning destroy struktur base model. Top-100 singular values Enc(Text) - Enc(Code) beberapa magnitude lebih rendah → **mapping Text→Code confined ke narrow subspace**. Hypothesis: mapping approximately linear (confirmed Table 14).

### 5. Ablation choices (Table 3, NL-RX-SYNTH)
- Baseline: 57.29%
- **LLM-JEPA (cosine)**: **71.46%** ✓
- $\ell_2$-norm: 2.22% (gagal)
- MSE distance: 70.64%
- Prepend [PRED] (vs append): 68.07%
- Code→Text (reverse): 65.70%
- InfoNCE: 34.40% (lebih rendah dari baseline!)

Cosine similarity vs MSE: tie (~71% masing-masing). Arah Text→Code > reverse. InfoNCE sangat buruk (curse of dimensionality issue? atau simpy mismatch untuk paired data?).

### 6. Scaling ke model reasoning
Qwen3-1.7B + LLM-JEPA di GSM8K: 44.32% → 45.00%. DeepSeek-R1-Distill-Qwen-1.5B: 13.87% → 15.04%. Gap kecil tapi statistically significant (p < 0.05). Belum blow-out untuk reasoning.

### 7. Pretraining from scratch (Table 2)
NL-RX-SYNTH dari random init Llama-3.2-1B: $\mathcal{L}_{\text{LLM}}$ = 54.38% vs $\mathcal{L}_{\text{LLM-JEPA}}$ = 60.59%. Gap +6.21%, p = 2.94e-4. **Preliminary only** — dataset kecil, bukan web-scale pretraining.

## Kritik / keterbatasan

### Diakui paper (Section 6)
1. **Compute 2×**: LLM-JEPA butuh 2 forward pass (Text + Code) plus 1 untuk Pred. Mitigated by loss dropout tapi tetap overhead substansial.
2. **Hyperparameter ($\lambda$, $k$) tuning**: 2D grid mahal, belum ada efficient algorithm.
3. **Needs two-view structure**: "While we restrict ourselves to datasets offering those non-trivial views, developing a mechanism akin to data-augmentation in vision would enable JEPA objectives to be used on any dataset." **Explicit future work.**

### Kritik saya (bukan dari paper)

4. **Parasit ke NTP**: ini **bukan** JEPA yang sebenarnya — augmentation ke objective autoregressive. LeCun's core thesis adalah LLM generative fundamentally flawed. LLM-JEPA hanya "bantu" LLM, tidak menggantikannya. Paper bahkan di conclusion: "maintain generative capabilities" — ini fitur, tapi juga menunjukkan LLM-JEPA tidak berani full-pivot.
5. **Tidak pakai distribution-matching anti-collapse** (VICReg, SIGReg). Mengandalkan NTP loss untuk stabilitas — yang memang jadi "regularizer implicit" karena memaksa hidden states meaningful untuk token prediction.
6. **Tidak hierarchical**. Masih flat. LeCun 2022 [H-JEPA](../concepts/hierarchical-jepa.md) belum diinstansiasi.
7. **Latent variable $z$ tidak ada**. Deterministic predictor. Multimodality di text (multiple plausible continuations) tidak di-handle.
8. **Encoder = LLM hidden state**. Tidak ada purpose-built text encoder seperti I-JEPA purpose-built image encoder.
9. **Pretraining from-scratch hanya di dataset synthetic kecil**. Belum ada web-scale pretraining dengan LLM-JEPA yang menggantikan NTP.
10. **Evaluasi terfokus ke generation tasks**. Tidak ada linear probe GLUE/SuperGLUE/BEIR untuk measure quality embedding langsung (analog I-JEPA linear probe ImageNet).
11. **Dibandingkan baseline yang lemah**: paper vs LLM-JEPA always vs NTP. Tidak ada komparasi dengan MLM (BERT), data2vec-text, SimCSE, ELECTRA.

## Relevansi untuk thesis kita

### Yang ini SELESAIKAN (mengurangi ruang riset)
- "Pertama JEPA for text" → **sudah** (LLM-JEPA).
- "JEPA augments LLM fine-tuning" → **sudah**, beats by large margin.

### Yang BELUM diselesaikan (masih ruang thesis)
1. **Pure text-JEPA tanpa NTP** (non-parasitic). LLM-JEPA = parasite. Belum ada yang berani full-pivot.
2. **Text-JEPA tanpa two-view dataset structure**. "Data augmentation for text" = explicit future work di paper. Solved untuk vision (crop, masking), tidak untuk text.
3. **LeJEPA recipe untuk text**: SIGReg (distribution-matching provable) + simple predictor + no-NTP. Belum ada.
4. **Hierarchical text-JEPA** (token → sentence → paragraph). Tidak tersentuh.
5. **Latent variable $z$ probabilistic** untuk multi-modal continuation. Tidak tersentuh.
6. **Web-scale from-scratch pretraining** pure JEPA untuk text. Paper hanya kecil synthetic.
7. **Pure-JEPA baseline yang beat MLM/data2vec-text di downstream linear probe** (bukan generation tasks). Tidak tersentuh.

### Insight yang bisa kita pinjam
- **Cosine similarity > $\ell_2$** untuk text embeddings (Table 3). Confirms hypersphere-style matching lebih natural untuk text.
- **InfoNCE gagal** di setting ini (34%). Non-contrastive approach (LLM-JEPA pakai direct cosine) lebih cocok.
- **Narrow subspace structure** Text - Code menunjukkan mapping lintas "view" punya geometri yang tractable — berita baik untuk distribution-matching approach.

### Angle godfather-level baru

**Refined thesis: "LeJEPA-Text" — pure text JEPA dengan SIGReg + masking, tanpa NTP dependence, tanpa two-view dataset requirement.**

Kalau kita bisa demo:
1. Pure LeJEPA-Text (no NTP) yang converge stabil di text corpus normal.
2. Outperform data2vec-text / MLM baseline di linear probe GLUE.
3. Tanpa augmentation artifactual (no back-translation, no paraphrase pair requirement).

Itu adalah "the missing piece" LeCun's agenda — proof bahwa text tidak butuh autoregressive generative objective untuk representasi yang superior.

## Lihat juga

- [LeCun 2022 AMI](lecun-2022-path-ami.md)
- [I-JEPA](i-jepa.md)
- [LeJEPA](lejepa.md) — mathematical foundation for SIGReg yang bisa di-port ke text
- [LeWM](lewm.md) — instansiasi SIGReg untuk world models
- [JEPA](../concepts/jepa.md)
- [Yann LeCun](../entities/yann-lecun.md)
- [Randall Balestriero](../entities/randall-balestriero.md)
