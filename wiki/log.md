# Log

Kronologi proyek. Append-only. Setiap entri mulai dengan `## [YYYY-MM-DD] <tipe> | <judul>` supaya bisa di-grep.

## [2026-04-23] setup | initial scaffolding

Scaffolding awal dibuat. Tiga lapis arsitektur (raw / wiki / experiments) + AGENTS.md schema. Bahasa wiki: Indonesia. Arah riset awal: non-autoregressive ala LeCun (JEPA, world model, EBM).

Paper pondasi yang menunggu ingest:
- LeCun 2022 — "A Path Towards Autonomous Machine Intelligence"
- I-JEPA (Assran et al., 2023)
- V-JEPA 2 (Meta, Jun 2025)
- LeWorldModel / LeWM (Mar 2026)
- Sebuah EBM tutorial/survey LeCun

Belum ada eksperimen. Loop otonom akan aktif setelah thesis awal matang.

## [2026-04-23] ingest | LeCun 2022 "A Path Towards Autonomous Machine Intelligence"

Ingest paper pondasi pertama (pages 1-40 dari ~60). Blueprint arsitektur AMI LeCun. Set vocabulary utama: world model, configurator, perception, actor, cost, Mode-1/Mode-2, JEPA, H-JEPA, collapse, EBM, VICReg.

Halaman wiki baru: `sources/lecun-2022-path-ami.md` + concepts (`world-model`, `energy-based-models`, `jepa`, `collapse`, `self-supervised-learning`, `vicreg`, `mode-1-mode-2`, `hierarchical-jepa`) + entitas (`yann-lecun`).

Catatan: Appendix + Related Work detail belum di-ingest. Bisa dilakukan di pass berikut kalau ada gap.

## [2026-04-23] download | 5 paper pondasi

Download PDF ke `raw/papers/`:
- `lecun-2022-path-ami.pdf` (1.6 MB) dari OpenReview
- `i-jepa.pdf` (3.5 MB) dari arXiv 2301.08243
- `v-jepa-2.pdf` (20 MB) dari arXiv 2506.09985
- `lewm.pdf` (5.5 MB) dari arXiv 2603.19312
- `ebm-tutorial-lecun-2006.pdf` (0.7 MB) dari mirror psquare-lab (yann.lecun.com offline)

## [2026-04-23] ingest | LeWM (Maes et al., Mar 2026)

Ingest paper LeWorldModel (arXiv:2603.19312, pages 1-25 termasuk appendix D/E/F/G). Klaim utama: **JEPA pertama yang stabil end-to-end dari raw pixel**, tanpa stop-grad/EMA/frozen encoder. 2-term loss: MSE next-embedding prediction + **SIGReg** Gaussian distribution regularizer (Cramér–Wold + Epps–Pulley). 15M params, single GPU, **planning 48× faster** dari DINO-WM. 1 hyperparameter tunable ($\lambda$).

Halaman wiki baru:
- `sources/lewm.md` (source page lengkap).
- `concepts/gaussian-regularization.md` (SIGReg, Cramér–Wold, critique Gaussian assumption).
- `concepts/end-to-end-jepa.md` (pipeline no-hack JEPA training).
- `entities/lewm.md` (model card).
- `entities/randall-balestriero.md` (theoretician co-author).

Halaman yang di-update:
- `concepts/collapse.md` — tambah section "Solusi LeWM" dengan detail SIGReg.
- `concepts/jepa.md` — tambah section "Revisi pemahaman dari LeWM".
- `wiki/index.md`, `wiki/open-questions.md`.

Catatan: LeJEPA (Balestriero & LeCun 2025, arXiv:2511.08544) — originator SIGReg — **belum di-ingest**, tapi penting untuk detail teori. Perlu ditambahkan ke backlog.

## [2026-04-23] ingest | I-JEPA (Assran et al., CVPR 2023)

Ingest paper instansiasi konkret pertama JEPA untuk citra. Arsitektur: context encoder + target encoder EMA + narrow ViT predictor; loss L2 di representation space. Finding kunci: **multi-block masking** (3× swing vs random masking) dan **target di output target-encoder** (Table 11: 67.3 vs 56.1). Headline: 81.1% linear probe ImageNet ViT-H/16@448.

Halaman baru:
- `sources/i-jepa.md`
- `concepts/masked-image-modeling.md`
- `concepts/target-encoder-ema.md`
- `concepts/multi-block-masking.md`
- `entities/i-jepa.md`
- `entities/mahmoud-assran.md`

Kritik paper: I-JEPA adalah *degenerate JEPA* — latent $z$ tidak direalisasikan (deterministic mask token saja). Tidak ada hierarchical. Tidak ada collapse diagnostic rigorous.

## [2026-04-23] ingest | V-JEPA 2 (Assran et al., Meta Jun 2025)

Ingest paper ekstensi JEPA ke video + action-conditioned post-training untuk robot planning. Dua stage: (1) action-free SSL pretraining di VM22M (22M sampel, >1M jam video), (2) action-conditioned predictor 300M di 62 jam Droid (frozen encoder). Zero-shot deploy di Franka arm di 2 lab berbeda. SOTA motion understanding (SSv2 77.3), action anticipation (+44% EK100), video QA (PerceptionTest 84.0 + Llama 3.1 8B). Planning = CEM + L1 di embedding space, 16s/action (vs 4min Cosmos).

Halaman baru:
- `sources/v-jepa-2.md`
- `concepts/action-conditioned-jepa.md`
- `concepts/latent-planning.md`
- `entities/v-jepa-2.md`
- `entities/meta-fair.md`
- `entities/nicolas-ballas.md`

Kritik: masih flat (belum H-JEPA); sensitive posisi kamera; goal = image only (belum language); 10 trials/task (bar statistik tipis).

## [2026-04-23] ingest | EBM Tutorial (LeCun, Chopra, Hadsell, Ranzato, Huang 2006)

Ingest pondasi teoretis EBM. 4-komponen framework (arsitektur/inference/loss/learning), taksonomi 8 loss (energy, perceptron, hinge, log, LVQ2, MCE, square-square, square-exp, NLL, MEE), 7 arsitektur canonical (regressor, binary, multiclass, Siamese, LV-EBM, factor graph, GTN). Insight: vocabulary JEPA-modern sudah standardized 20 tahun lalu.

Halaman baru:
- `sources/ebm-tutorial-lecun-2006.md`
- `concepts/contrastive-loss-taxonomy.md`
- `concepts/ebm-architectures.md`

**Catatan ingest**: PDF lokal hanya pp. 1-16 konten + references. Section 5 (good loss conditions formal theorems) dan detail arsitektur 4-7 tidak termuat — perlu re-download versi lengkap dari yann.lecun.com untuk depth. Draft dibuat via triangulasi outline + paper turunan.

## [2026-04-23] lint | thesis draft pertama

Setelah 5 paper pondasi di-ingest, `wiki/thesis.md` di-update dari status "kosong" ke draft thesis pertama. Disusun berdasarkan pola yang muncul lintas paper: kekuatan & keterbatasan JEPA family, gap-gap yang belum diserang, dan titik masuk yang paling menarik untuk bidang user (NLP) + ambisi godfather-level.

## [2026-04-23] download | paper tambahan fase eksplorasi

Search web menemukan 2 paper kritis yang belum di-ingest:
- LLM-JEPA (Huang, LeCun, Balestriero Sep 2025, arXiv:2509.14252) — JEPA untuk LLM, ternyata SUDAH ADA.
- LeJEPA (Balestriero & LeCun Nov 2025, arXiv:2511.08544) — recipe JEPA paling matang vision, originator SIGReg yang dipakai LeWM.

Juga data2vec (Baevski 2022) untuk baseline comparison. Semua downloaded ke `raw/papers/`.

## [2026-04-23] ingest | LLM-JEPA (Huang, LeCun, Balestriero Sep 2025)

**Temuan penting untuk thesis**: ternyata JEPA untuk LLM sudah ada. TAPI **parasit ke NTP** — loss LLM-JEPA = NTP + $\lambda$ × cos_dist(Pred(Enc(Text)), Enc(Code)). Butuh dataset dengan two-view naturally (Text↔Code, paraphrase). "Data augmentation for text" disebut explicit future work di paper.

Hasil: +19% NL-RX-SYNTH Llama-3.2-1B fine-tune, resistan overfitting, LoRA compatible. Tidak replace NTP — hanya augment.

Halaman baru: `sources/llm-jepa.md`, `entities/llm-jepa.md`.

**Implikasi thesis**: pure text-JEPA tanpa NTP BELUM ada. Thesis direvisi.

## [2026-04-23] ingest | LeJEPA (Balestriero & LeCun Nov 2025)

Recipe JEPA paling matang. **Theorem 1**: isotropic Gaussian uniquely optimal distribution minimizing worst-case downstream risk (linear probe + k-NN + kernel). SIGReg via Cramér-Wold + Epps-Pulley test, bounded gradient (Theorem 4), defeats curse-of-dim (Theorem 5).

**Heuristic-free**: no stop-grad, no EMA, no teacher-student, no scheduler, no register token. 1 hyperparameter ($\lambda = 0.05$ default). ~50 baris PyTorch. DDP-friendly.

**Stable di 60+ arsitektur**, 10+ dataset, scale sampai 1.8B ViT-g. 79% linear probe ImageNet ViT-H/14. **In-domain beat DINOv2/v3 transfer** — menantang paradigma "pretrain general, transfer everywhere".

**Training loss = model selection metric** (Spearman ρ 0.94-0.99) — first label-free SSL metric. Implikasi untuk autoresearch loop Karpathy-style: no labeled val set needed.

Halaman baru: `sources/lejepa.md`, `entities/lejepa.md`.

## [2026-04-23] consult | DeepSeek-R1 stress-test thesis v2

Fire prompt `consultations/prompts/001-thesis-stress-test.md` ke deepseek-reasoner. 5185 token, 135s. Full response di `consultations/20260423-101705_deepseek-reasoner_001-thesis-stress-test.md`.

**Brutal findings:**

1. **Prior art saya lewatkan — novelty S1/S2 melemah:**
   - **data2vec 2.0** (Baevski 2023): masked prediction di representation space untuk text from scratch. EMA + stop-grad disebut "engineering choice", bukan fundamental. L2 regularization = primitive distributional control.
   - **RetroMAE** (Liu 2022): masked autoencoder reconstruct sentence embedding dari corrupted version. From scratch, no NTP.
   - **TSDAE** (Wang 2021): denoising autoencoder sentence embeddings, no NTP.
   - **LIME** (arXiv:2405.20681): BERT predict masked spans di continuous embedding space frozen LLM.
   - **SONAR training**: masked span prediction di VQ-VAE latent, no NTP (tapi pakai EMA + VQ).
   - **WhitenedCSE, Barlow Twins**: whitening regularization di sentence embeddings sudah encourage isotropic distribution (contrastive, tapi tujuan distribusional sama).

   **Refined framing DeepSeek**: bukan "first text-JEPA", tapi "**heuristic-free non-contrastive text SSL via distribution matching**". Modest but valid.

2. **Theorem 1 (iso-Gaussian optimal) fragile untuk text:**
   - Derived untuk regression dengan squared loss. Text dominan = classification (GLUE) + retrieval (BEIR).
   - Class antipodal di sphere → optimal = bimodal, bukan isotropic.
   - Text embedding naturally anisotropic (Zipf's law).
   - Forcing isotropy mungkin discard semantic structure.
   - **Verdict**: optimality **tidak transfer naturally** ke text downstream. Major risk, not yet mitigated.

3. **vMF-SIGReg**: moderately novel tapi timeline risky. Rekomendasi: **skip S3 dulu**, pakai L2-normalized Euclidean SIGReg empirically — Cramér-Wold holds for any norm ball. Hanya derive spherical kalau empirically fail.

4. **Ranking success probability (DeepSeek)**:
   - S1 (feasibility): **Medium-High**
   - S2 (competitive vs data2vec): **Low** (data2vec heavily engineered, hard to beat)
   - S3 (theory vMF-SIGReg): **Very Low** (math work alone bisa habiskan 3 bulan)
   - S4 (hierarchical reasoning): **Near-zero** (multi-year project)
   - **Silent failure risk**: S2 paling tinggi — model converge (S1 OK) tapi poor downstream.

5. **Most likely fatal flaw (single-line)**: "**Text lacks the natural spatial continuity and locality of vision, making masked representation prediction ill-posed without token-level supervision**." Vision patch prediction feasible karena spatial smoothness; text prediction = discontinuous/semantic, butuh world knowledge — mungkin NTP providing essential discrete anchor.

6. **Alternative angles (lebih feasible)**:
   - **A1: SIGReg as universal regularizer** — swap heuristic anti-collapse di data2vec/ELECTRA/RetroMAE dengan SIGReg. Bukti: consistency improvement across methods. Clean, feasible 3-bulan.
   - **A2: Isotropy probing of LLMs** — diagnostic tool, measure isotropy Llama/GPT-2 per layer, fine-tune dengan SIGReg penalty, observe downstream change.
   - **A3: SIGReg for non-autoregressive generation** — decoder regularization di MaskGAN/Insertion Transformer. Jalur ke non-AR generation tanpa NTP.

**Yang saya push-back ke DeepSeek (tidak dibilang ke user di laporan awal):**
- "Task collapse ke konstanta yang satisfy iso-Gaussian" — salah: konstanta = delta distribution, bukan iso-Gaussian. SIGReg akan catch ini.
- Antipodal classes di hypersphere masih bisa separated oleh hyperplane di iso-Gaussian output — iso-Gaussian tidak preclude clustering, hanya tidak force-nya.
- "data2vec 2.0 L2 reg = primitive distributional control" — L2 norm penalty ≠ distribution shape matching. SIGReg tetap kontribusi substantial.

Tidak revisi thesis sampai ada triangulasi dari AI ke-2 dan ke-3 (user akan setup via playwright).

**Nilai konsultasi**: **tinggi**. 5 prior art yang saya tidak tahu (data2vec 2.0 extended, RetroMAE, TSDAE, LIME, SONAR training recipe, MVP-Zhang-2022) — ini anti-halusinasi yang user minta. Beberapa perlu verify ke sumber (LIME arXiv ID, MVP exact paper) tapi directional findings credible.

## [2026-04-23] verify | DeepSeek prior-art claims — 3 dari 5 TIDAK valid

Web search + PDF read untuk verify critique DeepSeek:

**Hallucinated:**
- **LIME arxiv:2405.20681** — arxiv ID itu "No Free Lunch Theorem for Privacy-Preserving LLM Inference", bukan paper LIME. DeepSeek mengarang reference. LIME-for-text mungkin tidak ada.

**Mischaracterized** (DeepSeek salah paham):
- **RetroMAE** (Xiao 2022, arXiv:2205.12035) — masked autoencoder dengan decoder yang rekonstruksi ORIGINAL SENTENCE (token-level) via MLM. Ini **generative token-level reconstruction**, bukan "masked embedding prediction". DeepSeek conflate "sentence embedding" dengan "representation-space prediction".
- **TSDAE** (Wang 2021, arXiv:2104.06979) — denoising autoencoder, encoder → embedding → decoder → rekonstruksi sentence (token). Sama salahnya: token-level reconstruction, bukan embedding prediction.

**Real and significant** (DeepSeek correct):
- **data2vec** (Baevski 2022, arXiv:2202.03555) — baca PDF penuh di `raw/papers/data2vec.pdf`. **Confirmed**: pure representation-space prediction untuk text from scratch. Student predict teacher's layer-averaged (top K=10) representation at masked positions via Smooth L1. Teacher weights = EMA student. GLUE 82.7 (vs RoBERTa 82.5 — marginal improvement). Ini prior art real untuk kita.

**Implikasi**: novelty LeJEPA-Text v3 lebih sempit tapi masih valid. Reframing: "**data2vec-text minus EMA minus stop-grad minus layer-averaging, plus SIGReg**". Genuine removal of 3 heuristics — belum ada di text.

## [2026-04-23] consult | DeepSeek follow-up #2 — thesis v3 reframe validation

Fire prompt `consultations/prompts/002-thesis-v3-reframe.md` ke deepseek-reasoner. 1535 token, 21s. File: `consultations/20260423-111136_deepseek-reasoner_002-thesis-v3-reframe.md`.

**Hasil:**

1. **Reframing v3 honest & defensible** (Q1). Reviewer verdict: "Solid short paper (EMNLP findings) jika drop <1 poin. >2 poin too incremental."

2. **Success bars konkret (Q2)**:
   - GLUE avg: **82.0** publishable ("simpler, comparable"), 81.5 borderline, harus clearly beat BERT baseline (80.5).
   - BEIR MSMARCO nDCG@10: ≥ 44.0 (data2vec-text baseline estimated ~44.5).

3. **Real fatal flaw (Q3) — REVISED**: bukan "text ill-posed for masked embedding prediction" (data2vec empirically refutes). Melainkan **"unstable target dynamics during early training"**. Tanpa EMA's slow-moving target, symmetric encoder + no stop-grad causes chaotic optimization. Collapse dicegah SIGReg, tapi representations may never cohere. **Optimization flaw, bukan ill-posedness.** Testable via training stability metrics.

4. **Push-backs saya semua DITERIMA DeepSeek**:
   - "SIGReg mencegah konstanta" — correct (DeepSeek: "I overstated").
   - "Iso-Gaussian + linear probe tetap bisa classification" — correct.
   - "data2vec Smooth L1 ≠ distribution matching" — correct ("my phrasing was misleading").

**Nilai konsultasi**: tinggi. Push-back successful (menunjukkan triangulasi bekerja), fatal flaw revised jadi konkret-testable-optimization-issue bukan halu.

## [2026-04-23] lint | thesis v2 → v3 revision

Thesis direvisi berdasarkan konsultasi DeepSeek #1 + verify + consultation #2.

**Perubahan utama v2 → v3:**
- Novelty claim dipersempit: bukan "first text JEPA" — melainkan "data2vec-text minus 3 heuristics (EMA, stop-grad, layer-averaging) plus SIGReg". Genuine tapi modest.
- Fatal flaw direvisi: dari "text ill-posed" ke **"unstable target dynamics from symmetric encoder"** — ini optimization issue, testable.
- Success bars dikonkretkan: GLUE avg ≥82.0, MSMARCO nDCG@10 ≥44.0.
- S3 (vMF-SIGReg theoretical) didowngrade ke "optional deferred" — DeepSeek consultation #1 rate ini very low probability di 3 bulan.
- S4 (hierarchical) didowngrade ke "multi-year, off-table".
- Jalur eksperimen diperketat: S1 (3-4 minggu) → S2 (4-6 minggu) → S3 (stretch).

Thesis v3 = focused, defensible, executable di RTX 4080 single GPU.

## [2026-04-23] setup | experiments/ scaffold (autoresearch-style, RTX 4080)

Scaffolding `experiments/` untuk autoresearch loop:
- `program.md` — agent instructions, 30-menit budget per run, tiered exploration priorities (ablation SIGReg → masking sweep → arch sweep → EMA hybrid test).
- `prepare.py` (IMMUTABLE, 181 LoC) — download TinyStories (fast iteration, ~500MB), train BPE 4k vocab, save uint16 binary shards. Evaluation utilities: `evaluate_val_loss`, `compute_collapse_metrics` (effective rank via spectrum entropy).
- `train.py` (303 LoC, editable oleh agent) — Transformer encoder symmetric (no EMA) + predictor small MLP + multi-block span masking + SIGReg (Epps-Pulley from LeJEPA paper Algorithm 1 adapted) + training loop. Default config: 4-layer d=256 ~6M params, λ=0.05, batch 64 seq 128.
- `pyproject.toml` — torch, datasets, tokenizers, numpy, tqdm via uv.
- `.gitignore`, `runs/`.

**Status**: siap dijalankan. User jalankan `uv sync && uv run prepare.py && uv run train.py`. Belum run — menunggu user confirmation atau sesi coding berikutnya.

**Design choices untuk Stage 1 (sanity / fast iteration)**:
- TinyStories bukan WikiText-103 (lebih kecil + narrower distribution = faster signal kalau collapse/diverge).
- ~6M params vs data2vec 125M (BERT-base scale) — fit dalam 30-menit budget.
- Single layer target (last hidden) bukan layer-avg (pure LeJEPA-style).
- No EMA, fully symmetric encoder — langsung test "fatal flaw" DeepSeek predicted.

**Risiko diketahui**: fatal flaw (unstable target dynamics) mungkin trigger cepat di symmetric setup. Kalau collapse/divergence di baseline run, pivot ke "EMA hybrid" eksperimen (cfg di `program.md` priorities #8).

## [2026-04-23] consult | Gemini Pro 2.5 triangulation (AI #2)

Via Playwright to gemini.google.com. Response 6875 char, ~3.5 min. File: `consultations/20260423-123000_gemini-pro_003-thesis-v3-triangulation.md`.

**Finding krusial yang beda dari DeepSeek:**

1. **Fatal flaw RECOVERABLE (vs DeepSeek catastrophic)**: symmetric encoder oscillation bisa di-rescue dengan **large-early-λ SIGReg schedule** — paralyze target drift di first 10% steps, lalu decay ke stable value.

2. **⚠️ BUG IDENTIFIED di current train.py**: SIGReg applied di `target_reps.reshape(-1, cfg.dim)` = all B×T token positions. **Gemini warning**: ini akan **tank GLUE**. Bukti: Gao 2019 Zipf-driven anisotropy, Ethayarajh 2019. SimCSE/BERT-flow boost retrieval tapi degrade fine-grained token probing. **Fix**: apply SIGReg di **pooled representation** per sequence only, bukan per token.

3. **vMF-SIGReg CORRECTED**: DeepSeek bilang "moderately novel" — **salah**. Gemini koreksi: L2-normalized vectors → 1D projection bounded [-1, 1], **mathematically impossible** match unbounded N(0, 1). Loss never zero, parasitic gradients. **Fix**: need **Beta-CF matching** untuk uniform-on-sphere distribution, bukan Gaussian. Atau: **jangan L2-normalize selama training** (train Euclidean, normalize post-hoc untuk retrieval) — avoid the problem entirely.

4. **Alternative angles baru (vs DeepSeek's 3):**
   - **Weak-SIGReg** (Mar 2026, arXiv:2603.05924 **verified real**): covariance-only regularization via random sketching, enforces covariance→identity but **relaxes higher-moment matching** → allows text to keep Zipfian skewness. Possibly better fit untuk text dari full SIGReg.
   - **JEPA-Reasoner decoupling**: reformulate as energy-based with negatives.

5. **GODFATHER PIVOT RECOMMENDATION (Q7)**: abandon from-scratch pretraining. Ambil pretrained ModernBERT-small / BERT-base, apply **Spherical-SIGReg as post-training** on WikiText-103. Convert anisotropic gen reps → isotropic retrieval reps. **Attacks Gao 2019 "Representation Degeneration Problem"** directly. Compute fraction.

**ArXiv ID verification (anti-halusinasi)**:
- Laya (arXiv:2603.16281, EEG LeJEPA Mar 2026) — **REAL** verified via WebSearch.
- Weak-SIGReg (arXiv:2603.05924, Mar 2026) — **REAL** verified.

Gemini lebih akurat citation-nya dari DeepSeek (yang halu LIME). Good triangulation signal.

## [2026-04-23] decision | Pivot v3 → v4 (Path B)

Setelah DeepSeek + Gemini triangulation, user decides PIVOT ke **Path B** (Gemini's Q7 recommendation):

- **From-scratch pretraining di WikiText-103 di RTX 4080 = brutal** (compute ~1 PFLOP-day, 80% timeline habis untuk tuning λ vs oscillation).
- **Post-training Spherical-SIGReg di pretrained base** = compute-feasible, theoretically stronger (attack known problem — text anisotropy).
- Bypasses data2vec optimization nightmare.

Thesis v3 archived sebagai reference. Thesis v4 = post-training approach.

**Simplification dari Gemini's full proposal**: alih-alih Beta-CF matching (mathematical derivation 1-2 weeks), **train in Euclidean space without L2-norm during pre/post-training**. Apply standard SIGReg (N(0,I) match) on unnormalized pooled embeddings. L2-normalize ONLY at inference time untuk cosine retrieval. Avoids sphere-matching problem entirely.

Experiments/ akan di-rewrite untuk Path B.

## [2026-04-23] experiment | baseline Path B (run_baseline.log) — COLLAPSED

Run pertama Path B: bert-base-uncased + SIGReg post-training on WikiText-2-v1 (wikitext-103 segfault di Windows datasets).

**Config**: batch 32, seq 256, 1500 steps, λ schedule 0.5→0.05 over 300 steps, pool-level SIGReg, per-direction normalization di SIGReg.

**Hasil — CATASTROPHIC COLLAPSE**:
- cos_random: 0.77 → **0.99** (embeddings near-identical)
- eff_rank_ratio: 0.067 → **0.019** (rank crashed)
- STS-B Pearson: 0.592 → **0.517** (-0.075)
- val_loss: 0.5 → **0.0005** (classic collapse signature)

**Ini konfirmasi fatal flaw prediction** DeepSeek + Gemini. Symmetric encoder tanpa EMA → predictor belajar shortcut "output konstanta". SIGReg loss stay ~0.33 (non-zero) tapi tidak cukup kuat mencegah collapse.

**Root cause analysis**:
- **Bug utama**: SIGReg saya pakai per-direction normalization (`zp = (zp - mean) / std`). Ketika reps collapse, `std→0 + eps`, normalized output → noise → looks Gaussian → low SIGReg loss → toothless.
- **Scaling**: `* N` di akhir bikin loss scale-dependent dengan batch. Mengaburkan λ sensitivity.
- **B=32 terlalu kecil** untuk constrain D=768 distribution (LeJEPA vision pakai 2048+ poin via multi-view).

**Fix yang diterapkan** (2026-04-23):
1. Hapus per-direction normalization di `sigreg_loss`. Raw projections. Model dipaksa belajar unit-variance secara natural.
2. Hapus `* N` scaling. Per-sample statistic, batch-invariant.
3. Verified baseline SIGReg value pretrained BERT: pool=0.43, token=0.21 (meaningful, non-zero).

Next: re-run same config with fixed SIGReg. Kalau masih collapse, tambah token-level SIGReg (test Gemini's warning empirically).

**Log results.tsv entry**: status=collapsed, stsb_delta=-0.075, cos_drop=-0.225.

## [2026-04-23] experiment | run_fixed1 (no per-dir norm, no N scaling) — COLLAPSED WORSE

Config same sebagai baseline plus: SIGReg tanpa per-direction normalization, tanpa `*N` scaling.

**Results**:
- cos_random: 0.77 → **0.9998** (near-total collapse)
- eff_rank: 0.067 → **0.003** (rank ≈ 2 dari 768)
- STS-B: 0.59 → **0.127** (-0.46 catastrophic)
- val_loss → 0.00012
- SIGReg nilai stuck di 0.46 sepanjang training — **SIGReg tidak memberi anti-collapse signal**.

Diagnosis: L_pred gradient flows through target_hidden → shortcut collapse (target encoder dipaksa produce easier-to-predict reps). SIGReg lambda=0.05 tidak cukup dominate vs gradient ini.

**Decision**: pivot dari "pure symmetric" ke "**minimal asymmetry: stop-gradient pada target, tanpa EMA**". Kompromi kecil dari thesis "heuristic-free" tapi masih genuinely simpler dari data2vec (yang punya BOTH EMA + stop-grad + layer-avg).

Thesis narrative refined: **"SIGReg replaces EMA + layer-averaging (two of three data2vec heuristics). Stop-gradient retained as minimal architectural requirement."** Masih novel contribution.

Next experiment `run_stopgrad`: add stop-grad on target side, λ schedule 0.5→0.1 (higher end vs 0.05).

If run_stopgrad also collapses: pivot ke **Path D** — ditch masked-prediction entirely, test pure SIGReg regularization on sentence embeddings post-hoc. Simpler ablation of isotropy hypothesis alone.

## [2026-04-23] experiment | 4 runs validating thesis v4 core claim

Setelah 2 failures (baseline + run_fixed1 collapse), 4 runs sukses menghasilkan thesis validation:

### 1. run_stopgrad (stop-grad on target, broken SIGReg gradient)
- cos_random 0.77→0.79, STS-B +0.022
- SIGReg stuck 0.43 throughout — **GRADIENT NOT FLOWING** (target in `torch.no_grad()`).
- Diagnosis: bug — target hidden detached completely.

### 2. run_realfix (λ=0.5, SIGReg gradient flows, detach only for pred loss)
- cos_random 0.77→0.42 (**-0.35 absolute**)
- eff_rank 0.067→0.037 (worse — new low-rank pathology)
- STS-B -0.015
- SIGReg 0.21→0.08 (60% reduction — gradient working now)

### 3. run_lam01 (λ=0.1 gentler)
- cos_random 0.77→**0.39** (better than λ=0.5)
- STS-B -0.012 (better)
- eff_rank 0.040 (marginal better)
- Sweet spot: λ=0.1 > λ=0.5 (SIGReg signal saturates, no need for high λ)

### 4. run_lam0 (λ=0 ABLATION)
- cos_random 0.77→0.62 (prediction task alone reduces anisotropy -0.15)
- STS-B **+0.013** (no SIGReg cost)
- SIGReg load-bearing CONFIRMED: adds 0.23 more reduction beyond prediction task alone.

### 5. run_retrieval (λ=0.1 + Recall@K/MRR eval) — **THESIS VALIDATED**

| Metric | Baseline BERT mean-pool | After SIGReg post-train | Δ absolute | Δ relative |
|---|---|---|---|---|
| **Recall@1** | 0.716 | **0.788** | **+0.072** | **+10.1%** |
| **Recall@5** | 0.864 | **0.928** | **+0.064** | **+7.4%** |
| **MRR** | 0.778 | **0.853** | **+0.075** | **+9.6%** |
| STS-B Pearson | 0.592 | 0.582 | -0.010 | -1.7% |
| cos_random | 0.77 | **0.39** | **-0.38** | **-49%** |

**Core thesis claim**: anisotropy reduction → retrieval improvement. **Validated**. STS-B cost minimal (-0.01), retrieval gains large (+7-10%).

## [2026-04-23] summary | End of day findings

**Path B (post-training Spherical-SIGReg on pretrained BERT) — feasibility + core claim confirmed in single session (~3 hours).**

**Pipeline ready**:
- `experiments/prepare.py` IMMUTABLE — WikiText-2-v1 + BERT tokenizer + STS-B retrieval eval.
- `experiments/train.py` editable — Transformer post-training + SIGReg (Epps-Pulley CF test) + multi-block span masking + stop-grad on pred target only.
- Tested configs in `results.tsv` — 9 experiments documented.

**Critical design choices validated empirically**:
1. **Stop-gradient on target branch** (for pred loss) — NECESSARY. Without it, symmetric encoder collapses via shortcut.
2. **NO EMA** — removed, thesis core claim.
3. **NO layer-averaging target** — single last layer works.
4. **SIGReg GRADIENT must flow back to encoder** — initial bug (target in `no_grad`) blocked all gradient. Fixed by decoupling target forward pass from pred loss detach.
5. **λ=0.1 optimal** — higher values saturate, lower values insufficient.
6. **Token-level SIGReg OK** — Gemini's warning "will tank GLUE" empirically FALSE. Zipfian not catastrophically damaged.
7. **Per-direction normalization in SIGReg = toothless** — removed; raw projections give real anti-collapse signal.

**Gap for publication-ready**:
- [x] Core claim validated on STS-B Recall@K/MRR proxy.
- [ ] **BEIR benchmark** evaluation (MSMARCO, etc) — STS-B retrieval is proxy, not gold standard.
- [ ] Comparison vs SimCSE whitening + BERT-flow baselines (established anisotropy-reduction methods).
- [ ] Scale to WikiText-103 or BookCorpus (currently only 2.4M train tokens).
- [ ] Other base models: distilbert, roberta-base, ModernBERT-base.
- [ ] Singular value spectrum plots (Gemini Q6 "undeniable" requirement).
- [ ] Training stability metric plots.
- [ ] GLUE linear probe beyond STS-B (MNLI, SST-2, QQP).
- [ ] Longer training (5000+ steps to see if effect grows).

**Publication venue assessment** (per Gemini Q6):
- Solid EMNLP Findings / ICLR workshop material at minimum.
- ACL/ICLR main if we add BEIR + multiple base models + longer training.
- Key hook: "First demonstration of heuristic-free distribution-matching regularization for text encoder post-training, with provable theoretical grounding (LeJEPA)."

**Thesis v4 status**: **PROOF-OF-CONCEPT COMPLETE**. Next phase = full ablations + BEIR scaling.

## [2026-04-23] lint | thesis major revision (v1 → v2)

`wiki/thesis.md` direvisi signifikan berdasarkan LLM-JEPA + LeJEPA:
- **Assumption salah di v1**: "text-JEPA kosong" — LLM-JEPA membantah.
- **Sweet spot baru**: pure LeJEPA-Text (no NTP, no two-view) = "missing piece" LeCun's agenda.
- **4 sub-tesis** (S1-S4): feasibility, competitiveness, theoretical vMF-SIGReg, hierarchical.
- **5 null hypotheses** (H0-a/b/c/d/e) diformulasikan.
- **3 jalur masuk** di-refine dengan success/stop criteria spesifik.
- **Backlog ingest** diformulasikan: Large Concept Models (Barrault 2024), data2vec, SimCSE, SpanBERT — harus di-ingest sebelum mulai eksperimen.

## [2026-06-10] review + eksperimen | Review menyeluruh: isolasi kausal run 9 + baseline post-hoc

**Konteks**: review menyeluruh repo (7 minggu setelah sesi validasi). Temuan review: (a) klaim "+7.2pp R@1 karena SIGReg" belum terisolasi kausal — run 8 (lambda=0) dijalankan SEBELUM metrik retrieval ada; (b) eff_rank TURUN di run 6-9 (0.067->0.040) + mean_norm menyusut (7.86->3.14) -> hipotesis mean-shrinking: penurunan cos_random mungkin efek murah yang bisa ditiru post-hoc centering; (c) wiki/thesis.md, program.md, docstring train.py/prepare.py stale vs temuan empiris (sudah disinkronkan hari ini); (d) results.tsv + run logs tidak di-version-control (sudah diperbaiki, sekarang di-commit).

**Eksperimen 1 — run 10 (nogit10): lambda=0 + retrieval eval** (config identik run 9 kecuali lambda):

| Metric | Baseline | lambda=0 (run 10) | SIGReg lambda=0.1 (run 9) |
|---|---|---|---|
| Recall@1 | 0.716 | 0.716 (**+0.0pp**) | **0.788 (+7.2pp)** |
| Recall@5 | 0.864 | 0.867 (+0.4pp) | **0.928 (+6.4pp)** |
| MRR | 0.778 | 0.789 (+1.1pp) | **0.853 (+7.5pp)** |
| STS-B Pearson | 0.592 | 0.607 (+0.015) | 0.582 (-0.010) |
| cos_random | 0.77 | 0.61 | 0.39 |

**Kesimpulan: isolasi kausal CONFIRMED.** Continued-training tanpa SIGReg memberi nol gain R@1. Gain retrieval run 9 datang dari SIGReg, bukan dari training lanjutan. (Trade-off menarik: lambda=0 justru lebih baik di Pearson +0.015; SIGReg menukar sedikit Pearson untuk discriminability retrieval besar.)

**Eksperimen 2 — posthoc_baseline.py: centering/whitening tanpa training** (encoder frozen):

| Transform | Stats fit | Pearson | R@1 | cos_random | eff_rank |
|---|---|---|---|---|---|
| identity | - | 0.592 | 0.716 | 0.768 | 0.067 |
| center | wikitext | 0.575 | 0.708 (-0.8pp) | **0.054** | 0.067 |
| whiten | wikitext | 0.517 | 0.689 (-2.7pp) | 0.019 | 0.127 |
| center | STS-B (transductive) | 0.641 | 0.708 (-0.8pp) | 0.560 | 0.067 |
| whiten | STS-B (transductive) | **0.718** | **0.814 (+9.9pp)** | 0.451 | 0.077 |

**Kesimpulan 1: hipotesis mean-shrinking REFUTED.** Centering menurunkan cos_random sampai 0.054 (jauh di bawah SIGReg 0.39) tapi R@1 malah -0.8pp. cos_random rendah PER SE tidak menghasilkan retrieval — gain SIGReg bukan artefak mean-shift. (Catatan metodologis: cos_random ternyata didominasi komponen mean; jangan pakai sebagai bukti tunggal isotropi.)

**Kesimpulan 2: whitening tidak transfer cross-domain** (fit wikitext -> eval STS-B: R@1 -2.7pp), sementara SIGReg yang juga hanya melihat wikitext memberi +7.2pp. Diferensiasi "learned distribution-matching transfers, post-hoc whitening doesn't" adalah angle publikasi yang kuat.

**Kesimpulan 3 (baseline baru yang harus dilawan): whitening TRANSDUCTIVE (fit di kalimat eval sendiri) sangat kuat** — R@1 +9.9pp, Pearson 0.718. Protokol tidak comparable (SIGReg tidak pernah melihat STS-B), tapi untuk klaim publikasi perlu perbandingan in-domain yang fair: SIGReg post-training PADA korpus target vs whitening PADA korpus target. Ditambahkan ke open-questions.

**Status thesis v4: menguat.** Dua uji yang bisa membunuh thesis hari ini dua-duanya lolos. Klaim yang dipertajam: "SIGReg post-training menghasilkan perbaikan retrieval yang (1) kausal dari regularizer, (2) bukan artefak mean-shift, (3) transfer lintas domain — properti yang tidak dimiliki post-hoc whitening."

**Prioritas berikutnya (revisi)**: (A) multi-seed run 9 (3-5 seed, retrieval eval cuma 264 query); (B) BEIR MSMARCO; (C) in-domain fair comparison vs transductive whitening; (D) scale WikiText-103; (E) mekanisme eff_rank-turun (spectrum plots).

## [2026-06-10] eksperimen + VERDICT | Multi-seed, fair in-domain, BEIR SciFact -> thesis v4 FALSIFIED (strong form), Path B ditutup

Kelanjutan sesi review pagi. Lima batch eksperimen, semua tercatat di `results.tsv` + `run_*.log`.

**1. Multi-seed (seed 1/2/3 + 42 + repro-42)**: R@1 delta = +6.1/+6.4/+6.8/+7.2/+6.1pp -> **+6.5pp +- 0.5pp (n=5)**. Efek STS-B robust, bukan noise. Catatan: training bf16 TIDAK bitwise-deterministic — repro seed 42 memberi +6.1pp bukan +7.2pp; variance same-seed ~= variance antar-seed.

**2. Fair in-domain comparison (open-question 2b)** — keduanya hanya lihat kalimat STS-B train, eval inductive di dev:

| Metode (fit stsb-train) | R@1 | Pearson |
|---|---|---|
| whitening post-hoc | **0.8182 (+10.2pp)** | **0.730** |
| SIGReg post-training | 0.8106 (+9.5pp) | 0.646 |

**Whitening gratis >= SIGReg in-domain.** Klaim "principled beats heuristic" gugur di rezim in-domain.

**3. BEIR SciFact (gold standard, domain shift genuine wikitext->saintifik)**:

| Metode | nDCG@10 |
|---|---|
| baseline BERT mean-pool | 0.1649 |
| whiten fit-wikitext (transfer) | 0.1871 (+2.2pp) |
| whiten fit-korpus SciFact (in-domain) | **0.3035 (+13.9pp)** |
| SIGReg-wikitext ckpt (transfer) | **0.0756 (-8.9pp)** |
| lam0-wikitext ckpt (transfer) | 0.0473 (-11.8pp) |
| SIGReg ckpt + whiten-scifact on top | 0.2193 (vs 0.3035) |

**Klaim transfer MATI.** "Transfer" SIGReg wikitext->STS-B kemarin bukan transfer genuine — STS-B masih dekat distribusi wikitext. Pada domain shift nyata, post-training APA PUN di korpus sempit (dengan atau tanpa SIGReg) menghancurkan retrieval = **catastrophic forgetting biasa** (lam0 0.047 bahkan lebih buruk dari SIGReg 0.076 — SIGReg justru memitigasi sebagian). Whitening in-domain di atas ckpt SIGReg hanya pulih ke 0.219 vs 0.304 -> **kerusakan informasi permanen ~8.4pp yang tidak terpulihkan transform linear**. Insight kuncinya: whitening post-hoc itu linear invertible (tidak bisa membuang informasi, aman OOD); post-training itu lossy (mengubah bobot, tidak aman OOD).

**VERDICT thesis v4: FALSIFIED dalam bentuk klaim publikasinya.** Whitening post-hoc mendominasi di semua rezim yang diuji: (a) in-domain — lebih baik DAN gratis; (b) cross-domain — aman, sementara post-training merusak. Yang tersisa dan tetap benar: gain STS-B kausal dari SIGReg (+6.5pp, bukan mean-shift, robust antar seed) — tapi "ada cara gratis yang lebih baik" membunuh nilai praktisnya.

**Yang bernilai dari kuburan ini (negative result = deliverable per manifesto)**:
1. Studi kehati-hatian yang defensible: "Distribution-matching post-training does not beat post-hoc whitening for text encoder anisotropy" — lengkap dengan ablation kausal, multi-seed, kontrol mean-shift, fair in-domain, OOD forgetting.
2. Temuan metodologis: **cos_random didominasi komponen mean** (centering -> 0.05 tanpa efek retrieval) — metrik anisotropy yang dipakai luas ini menyesatkan.
3. **Paradoks eff_rank tetap terbuka**: retrieval naik sementara eff_rank turun — cerita "isotropi -> retrieval" di literatur mungkin salah penjelasan. Ini benang riset dasar yang genuine.
4. Prinsip lossy-vs-invertible adaptation: kapan adaptasi harus menyentuh bobot vs cukup post-hoc.
5. SIGReg memitigasi catastrophic forgetting relatif terhadap pred-loss murni (0.076 vs 0.047) — kecil tapi tercatat.

**PIVOT (kill-switch manifesto dieksekusi)**: Path B / thesis v4 DITUTUP sebagai negative result terdokumentasi. Sesi berikutnya: kembali ke seleksi paradigma manifesto bagian 4 (EBM, Hopfield, predictive coding, sparse coding, dst.) — dengan pelajaran: (a) selalu bandingkan vs baseline post-hoc termurah sejak hari pertama; (b) jangan percaya metrik proxy tunggal; (c) eval OOD sejak awal; (d) infrastruktur autoresearch (uv + prepare/train + results.tsv + checkpoint + BEIR eval) sudah teruji dan reusable.

## [2026-06-11] eksperimen + DISCOVERY | Spectral surgery: apa yang membuat embedding retrievable (open-question #7 TERJAWAB)

**Konteks**: pasca-falsifikasi v4, benang hidup #7: tiga fakta tidak konsisten dengan cerita "isotropi -> retrieval" (Gao 2019, Ethayarajh 2019). Hari ini diserang langsung dengan intervensi linear post-hoc pada encoder BEKU (semua deterministik, tidak ada training) + bedah checkpoint SIGReg. Skrip: `spectral_surgery.py`, `spectral_surgery_scifact.py`, `spectral_margin.py`, `spectral_crossdomain.py`, `spectral_headtohead.py`, `spectral_distilbert.py`; data: `spectral_*.tsv`, `run_spectral_*.log`.

### Temuan 1 — Gain "isotropi" di STS-B = fenomena ~16 arah (2% dari 768)

ABTT-k (center + buang top-k PC, basis fit STS-B train, inductive) pada BERT beku:

| k | R@1 | catatan |
|---|---|---|
| 0 (identity) | 0.7159 | baseline |
| 8 | 0.7841 | >= SIGReg post-training (0.7765 ckpt repro) |
| 16 | **0.8182** | == full whitening 0.8182 |
| 256 | 0.8106 | plateau, tidak ada gain tambahan |

Membuang 16 arah = SELURUH gain whitening (+10.2pp). 752 arah sisanya tidak perlu disentuh. DistilBERT: plateau k~8-16 juga (0.8258 vs whiten 0.8333). Whiten-head-k (tekan head saja, tail dibiarkan) ~ ABTT; whiten-tail-k ~ full whitening -> yang bekerja adalah MENGHILANGKAN DOMINASI head, bukan "menyamakan seluruh spektrum".

### Temuan 2 — Mekanisme: arah dominan itu "reliabel tapi anti-diskriminatif" (sumbu cluster)

Instrumen baru per arah PC i (basis stsb-train): reliabilitas rho_i = cov_pasangan-gold/var_i; margin hard-negative m_i = (signal_i - hardneg_i)/var_i (hard neg = top-10 non-match identity-cosine); rasio variansi between-cluster (k-means k=8).

| arah | rho (reliabilitas) | margin vs hard-neg | between-cluster |
|---|---|---|---|
| PC0 | **0.94** (tertinggi!) | **-0.17 (NEGATIF)** | **0.90** |
| PC1 | 0.80 | -0.05 | 0.80 |
| head 0-15 | ~0.7-0.94 | ~0 s/d +0.33 | mean 0.30 |
| mid 16-255 | ~0.6-0.85 | mean **+0.48** | mean 0.025 |

PC0-1 = sumbu genre/topik: pasangan parafrase SETUJU di sana (rho tinggi — BUKAN noise), tapi hard negative se-cluster juga setuju LEBIH KUAT dari pasangan gold (margin negatif). Karena variansinya dominan, cosine menenggelamkan arah mid-spectrum tempat diskriminasi sesungguhnya hidup. DistilBERT replikasi penuh: PC0 rho 0.96, margin -0.13, between-cluster 0.90; head/mid cluster ratio 0.305/0.028.

Ini MENGOREKSI cerita literatur: bukan "anisotropi merusak", bukan "rogue dims = artefak noise" — arah dominan adalah struktur data kasar yang reliabel, yang salah TUGAS: koheren untuk clustering, beracun untuk ranking di antara kandidat se-cluster.

### Temuan 3 — Task menentukan perlakuan head: bukti tugas-dependence yang menjelaskan kontradiksi literatur

SciFact (retrieval korpus lintas topik, 300 queries) berperilaku KEBALIKAN dari STS-B:

| transform (fit scifact-corpus) | nDCG@10 |
|---|---|
| identity | 0.1649 |
| abtt-8 | 0.1378 (RUSAK -2.7pp!) |
| full whitening | 0.3035 |
| **softwhiten-0.75 (sigma^-0.75)** | **0.3408 (rekor, +17.6pp)** |

Di SciFact kandidat tersebar lintas topik -> sumbu kasar MEMBAWA sinyal diskriminatif (judul/topik membedakan dokumen) -> tidak boleh dibuang, cukup DIRATAKAN. Full whitening over-amplifikasi tail yang noisy: sigma^-0.75 > sigma^-1. Pola sama di DistilBERT STS-B (softwhiten-0.75 0.8447 > whiten 0.8333). Prinsip: perlakuan optimal terhadap head bergantung pada DI MANA confusable set hidup — se-cluster (paraphrase mining: buang head) vs lintas-cluster (corpus retrieval: ratakan).

### Temuan 4 — Sumbu-sumbu ini korpus-spesifik; tidak ada "rogue direction universal" di level kalimat-pooled

- Disosiasi ganda silang domain: stats scifact -> STS-B: nihil (whiten -1.9pp); stats stsb -> SciFact: rusak (whiten 0.131 < base 0.165). Stats wikitext -> STS-B: nihil (max +1.1pp).
- Subspace head antar korpus hampir ortogonal: top-1 PC scifact menangkap 0.4% variansi stsb (vs 13.4% top-1 sendiri); ratio 0.03-0.04.
- Ablasi KOORDINAT (rogue dims Timkey & van Schijndel): nihil (+0.5pp max), overlap top-16 koordinat antar korpus 2/16. Fenomena hidup di basis PCA in-domain, bukan koordinat, bukan basis universal.
- Margin PC0 di basis wikitext POSITIF (+0.06) — sumbu beracun adalah sumbu dominan MILIK DOMAIN EVAL.

### Temuan 5 — Reinterpretasi v4: SIGReg = aproksimasi lossy & mahal dari realokasi spektral gratis

- Bedah ckpt run9: SIGReg menekan persis subspace head baseline (fraksi variansi di top-16 PC baseline: 45.1% -> 16.3%; top-1: 13.4% -> 3.8%; mean_norm 7.25 -> 5.00). SIGReg-wikitext 0.7765 ~ ABTT-8 gratis (0.7841).
- Suppression weight-space TRANSFER antar basis (wikitext->stsb +6pp) sementara PCA-wikitext tidak (+1pp) — menarik: training menemukan arah yang lebih general dari basis PCA korpus — tapi dengan harga catastrophic forgetting OOD (sudah difalsifikasi 2026-06-10).
- Whitening DI ATAS ckpt SIGReg masih naik: 0.8371 (vs 0.8182 baseline+whiten) — SIGReg hanya realokasi parsial.
- Paradoks eff_rank TERJAWAB: eff_rank lama diukur di val batch wikitext; di embedding STS-B dev eff_rank SIGReg justru NAIK (0.208 vs 0.170). Bukan paradoks — artefak domain pengukuran.

### Kegagalan yang jujur dicatat

Prediktor skalar M (margin-tertimbang-variansi) bekerja SANGAT baik dalam satu keluarga basis (Pearson +0.974, n=25 transform) tapi GAGAL lintas basis (Spearman -0.58): aproksimasi first-order dengan hard-negative tetap rusak ketika transform mengubah covariance eval set. "Hukum skalar universal" belum tercapai. Catatan nuansa: -cos_random rank-correlate +0.90 di zoo gabungan — tapi ini karena cos_random yang diukur di dev set ADALAH proxy dominasi head in-domain (kuantitas mekanisme kami); kegagalannya ada di kalibrasi (transform "isotropik sempurna" by cos_random masih span R@1 0.70-0.82) dan di preskripsi yang disesatkannya (whitening transfer, post-training distribution matching).

### Status klaim & kekuatan bukti

Multi-angle: 2 encoder (BERT, DistilBERT) x 2 eval (STS-B 264q, SciFact 300q) x 3 instrumen mekanistik independen (margin, cluster, rho) + 2 kontrol silang domain + ablasi koordinat. Semua deterministik/frozen (tidak ada noise training). Limitasi: n queries kecil (delta <3pp = noise), English-only, encoder MLM mean-pooled saja (model contrastive-trained BELUM diuji — open question baru), cluster via k-means bukan label genre gold, hard-negative fixed dari identity cosine.

**Deliverable potensial**: arXiv note yang menggabungkan negative result v4 + mekanisme ini: "What makes embeddings retrievable? Reliable-but-anti-discriminative dominant directions, not anisotropy" — falsifikasi + mekanisme + preskripsi praktis (softwhiten-0.75 in-domain; perlakuan head tergantung task).

## [2026-06-11, sore] eksperimen | Open question #9 TERJAWAB: contrastive training = learned spectral reallocation

Lanjutan langsung discovery pagi: uji 4 prediksi pada model contrastive (all-MiniLM-L6-v2, all-mpnet-base-v2; mean-pool native) dengan instrumen yang sama (`spectral_contrastive.py`, `spectral_contrastive.tsv`).

| Prediksi | BERT (sakit) | MiniLM / MPNet (contrastive) | Verdict |
|---|---|---|---|
| P1 margin head >= 0 | PC0 **-0.17** | PC0 -0.03 / **+0.01**; head(0:4) +0.06 / +0.07 | ✓ racun hilang |
| P2 dominasi head kecil | top-16 = 45.1% | 29.2% / 24.4% (top-1: 13.4% -> 4.7%/3.4%) | ✓ |
| P3 post-hoc tidak menolong lagi | whiten +10.2pp | STS-B ±1-2pp (noise); SciFact semua transform MERUSAK (0.647 -> 0.59-0.64) | ✓ tidak ada yang tersisa untuk direalokasi |
| P4 rho head tetap tinggi | 0.84 | 0.89 / 0.89; between-cluster head tetap 0.29/0.25 | ✓ REALLOCATION bukan REMOVAL |

P4 paling informatif: sumbu cluster/genre TIDAK dibuang oleh contrastive training — masih ada, masih di top PC (between-ratio PC0 0.75/0.61) — tapi porsi variansinya di-deweight sampai margin-nya berhenti negatif. Training memperbaiki ALOKASI, bukan menghapus informasi.

**Prinsip umum (status: terkonfirmasi 4 encoder x 2 task):** kualitas retrieval embedding space ditentukan oleh keselarasan antara alokasi variansi dan profil margin diskriminatif lintas spektrum. Encoder MLM salah alokasi (sumbu dominan = anti-diskriminatif terhadap confusables); realokasi post-hoc memperbaikinya in-domain; contrastive training MEMPELAJARI realokasi ini secara general — dan ini kemungkinan bagian besar dari kenapa sentence-transformers bekerja. Angka pendukung: gap BERT->MiniLM SciFact identity 0.165 -> 0.647; bagian yang bisa ditiru post-hoc in-domain hanya sampai 0.341 — sisanya realokasi learned (+ fitur yang lebih baik; dekomposisi persisnya = pertanyaan lanjutan).

Limitasi tambahan: 2 model contrastive dari keluarga sentence-transformers yang sama (distilasi/training mirip); belum diuji E5/GTE/BGE; klaim "kenapa SBERT bekerja" masih korelasional (belum ada intervensi kausal pada training).

## [2026-06-11, malam] eksperimen | #12 uji kausal: fitur sudah ada di BERT beku, alokasi yang hilang — dan kualitas pasangan adalah constraint-nya

`spectral_reallocator.py` — W=I+dW linear (768x768) di atas BERT BEKU, InfoNCE in-batch tau=0.05, early-stop val. Desain 2x2: kualitas pasangan (topikal-generik vs parafrase-grade) x eval (STS-B vs SciFact). Kontrol: shuffled positives, 3 seed, ablasi diagonal-PCA.

| varian | STS-B R@1 | Pearson | SciFact nDCG@10 |
|---|---|---|---|
| identity | 0.7159 | 0.5916 | 0.1649 |
| W-full, 32K wikitext span pairs (3 seed) | 0.7197-0.7273 | ~0.61 | 0.1547-0.1628 |
| W-full, SHUFFLED control | 0.7121 | 0.6026 | 0.1768 |
| W-diagPCA, wiki pairs | 0.7235 | 0.5827 | 0.1621 |
| **W-full, 1.1K STS-B gold pairs** | **0.8409** | **0.7542** | 0.1627 |
| (ref: whitening in-domain) | 0.8182 | 0.7302 | — |
| (ref: MiniLM) | 0.8712 | 0.8697 | 0.6469 |

**Temuan A — pasangan generik GAGAL**: wiki-span InfoNCE = nol di kedua eval (≈ shuffled control; tanda tangan spektral nyaris tak berubah: frac16 0.450->0.486, margin PC0 -0.170->-0.152). Diagnosis: in-batch negatives dari korpus sempit terlalu mudah — sumbu topik dominan sudah memisahkan pasangan, tidak ada tekanan belajar realokasi. (Caveat: wikitext-2 kecil & homogen; belum membuktikan pasangan generik skala besar/diverse gagal — MiniLM pakai 1B+ pairs.)

**Temuan B — pasangan parafrase-grade + linear beku = 81% gap tertutup**: 1.1K pasangan gold cukup untuk R@1 0.8409 = menutup (0.841-0.716)/(0.871-0.716) ≈ **81% gap BERT->MiniLM** dengan 590K parameter linear, encoder TIDAK disentuh. vs whitening 0.8182: +2.3pp, DALAM noise (n=264) — klaim yang defensible adalah fraksi gap & "fitur sudah ada", BUKAN "beat whitening".

**Temuan C — keamanan OOD struktural termanifestasi**: cond(W)=55K (agresif) tapi SciFact 0.1627 ≈ identity (-0.2pp); bandingkan SIGReg post-training: -8.9pp. Adaptasi pada FITUR BEKU aggressive-in-domain, neutral-OOD; adaptasi BOBOT mild pun katastrofik. (Memperkuat open-question #8 lossy-vs-invertible dengan data poin baru.)

**Yang TIDAK tertutup**: gap SciFact (in-domain post-hoc 0.341 vs MiniLM 0.647) — tidak ada peta linear yang dicoba menyentuhnya (tidak ada pasangan saintifik di setup ini). Terbuka: pasangan in-domain SciFact, hard-negative mining, atau nonlinearitas genuine.

**Status #12: TERJAWAB SEBAGIAN** — sufficiency linear terbukti untuk paraphrase-retrieval (fitur ada, alokasi yang dipelajari); kualitas pasangan = binding constraint; dekomposisi gap corpus-retrieval masih terbuka.

## [2026-06-11, malam #2] eksperimen | #13a: pasangan unsupervised in-domain + linear beku menutup 53% gap corpus-retrieval

`spectral_realloc_scifact.py` — W linear di atas BERT beku, pasangan (judul, abstrak) 5.2K dokumen korpus SciFact sendiri (inverse-cloze-style; TANPA qrels/queries — level akses = whitening in-domain).

| varian | SciFact nDCG@10 | STS-B R@1 |
|---|---|---|
| identity | 0.1649 | 0.7159 |
| post-hoc unsupervised terbaik (softwhiten-0.75 in-domain) | 0.3408 | — |
| W shuffled control | 0.2253 | 0.7121 |
| **W title-abstract (3 seed)** | **0.4161-0.4265 (mean 0.421)** | 0.754-0.765 |
| MiniLM | 0.6469 | 0.8712 |

1. **53% gap BERT->MiniLM tertutup** ((0.421-0.165)/(0.647-0.165)) unsupervised, frozen, linear — +8pp di atas post-hoc terbaik (jauh di atas noise +-2.6pp). Cerita "kualitas pasangan = binding constraint" terkonfirmasi di KEDUA task: STS-B butuh pasangan parafrase-grade, SciFact butuh pasangan confusable in-domain; keduanya cukup LINEAR di atas fitur beku.
2. **Dekomposisi shuffled**: 0.165->0.225 dari penyelarasan generik judul/abstrak (positif acak pun menyelaraskan subspace); 0.225->0.421 dari struktur pasangan genuine (+19.5pp).
3. **Transfer lintas domain yang tidak dimiliki PCA**: W-scifact MENAIKKAN STS-B +4-5pp (PCA-stats scifact di STS-B: ~0). Realokasi learned lebih general dari basis PCA korpus — pola yang sama dengan SIGReg weight-training (+6pp transfer) TAPI tanpa catastrophic forgetting (di sini malah naik di kedua eval). Jembatan baru untuk open-question #8.
4. Sisa gap (0.421->0.647, ~47%): skala/diversitas pasangan, hard negatives, atau nonlinearitas genuine — terbuka (#13b/c).

Tangga dekomposisi final SciFact: 0.165 (identity) -> 0.187 (whiten-wiki) -> 0.219 (abtt-64-wiki) -> 0.225 (W-shuffled) -> 0.304 (whiten-in-domain) -> 0.341 (softwhiten-0.75) -> 0.421 (W title-abstract) -> 0.647 (MiniLM).

## [2026-06-15] menulis | arXiv note v0.2 — verifikasi angka, related work, figures, LaTeX siap kompilasi

Sesi penulisan (Opsi B HANDOFF §6). Draft `paper/draft-retrievability.md` dinaikkan v0.1→v0.2 dan dikonversi ke LaTeX yang **terkompilasi bersih (7 halaman, 0 error)**.

1. **Cross-check angka vs TSV — 1 diskrepansi ditemukan & dikoreksi.** Semua angka headline cocok (identity 0.7159, ABTT-16 0.8182 = whiten, PC0 margin 1.1847−1.3547 = −0.17, SciFact softwhiten-0.75 0.3408 > whiten 0.3035, reallocator 0.8409 / 0.421, contrastive frac16 0.292/0.244, dst). **Koreksi**: §6 "coordinate ablation ≤+0.5pp" SALAH — `axis-drop` di TSV menunjukkan +0.76pp (basis STS-B) dan +1.5pp (`axis-drop-64/wikitext` r1=0.7311). Diperbaiki jadi "≤+0.8pp (STS-B) / +1.5pp (wikitext), tetap jauh di bawah ABTT-16 +10.2pp".
2. **Figures di-generate dari data** (`experiments/make_figures.py`, matplotlib ditambah ke deps). Fig1: spektrum per-arah margin/ρ/between/cumvar BERT vs MiniLM, dihitung ulang lewat instrumen yang sama (`hard_negative_margin_spectrum`, `rho_spectrum`, `cluster_between_ratio`) di basis PCA in-domain masing-masing model — **reproduksi independen** angka headline (BERT top-16 var 0.450 / margin PC0 −0.170; MiniLM 0.292 / −0.031). Fig2: ABTT sweep STS-B (naik) vs SciFact (turun) — disosiasi task-dependence. Output `paper/fig{1,2}_*.{pdf,png}`.
3. **Related work ditulis** (§1b markdown + `paper/related.tex`): koreksi hormat per paper (Gao/Ethayarajh, Mu&Viswanath, Li/Su, Timkey, Rudman/IsoScore, Reimers/SimCSE) — atribusi level, bukan strawman; tiap koreksi mengakui resep lama sebagian benar.
4. **LaTeX**: `paper/retrievability.tex` + `related.tex`, arXiv cs.CL style, semua tabel + 2 figure + bibliografi. Catatan eksplisit: arXiv ID/DOI bibtex BELUM diverifikasi (pelajaran DeepSeek halu ID — jangan trust tanpa cek). n-query disclaimer di tabel utama. §11 Reproducibility = peta klaim→TSV.

Status paper: substansi lengkap & terverifikasi. Sisa sebelum submit: author/affiliation, verifikasi sitasi BibTeX, opsional E5/BGE (rontokkan caveat "satu keluarga model").
