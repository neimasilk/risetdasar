# Handoff — risetdasar (per 2026-06-15)

Dokumen handoff untuk pick-up sesi berikutnya. Baca ini dulu sebelum apapun. Konstitusi proyek: `wiki/manifesto.md` (posisi thesis v4 relatif manifesto: lihat seksi "Posisi terhadap manifesto" di `wiki/thesis.md`).

---

## -1. UPDATE 2026-06-15 — arXiv note v0.2: terverifikasi, figures + LaTeX siap

Opsi B HANDOFF §6 dieksekusi. **`paper/draft-retrievability.md` v0.2** + **`paper/retrievability.tex` (+`related.tex`) yang terkompilasi bersih (7 hal, 0 error, `pdflatex` ×2)**.

- **Verifikasi angka**: semua headline cocok vs `experiments/spectral_*.tsv`. Satu diskrepansi dikoreksi: §6 coordinate ablation "≤+0.5pp" → fakta TSV +0.8pp (STS-B) / +1.5pp (wikitext, `axis-drop-64/wikitext`=0.7311). Masih ≪ ABTT-16 +10.2pp.
- **Figures** (`experiments/make_figures.py`, butuh `uv run`; matplotlib sudah di deps): Fig1 spektrum BERT-vs-MiniLM (margin/ρ/between/cumvar, dihitung ULANG lewat instrumen yang sama = reproduksi independen: BERT top-16 var 0.450/margin PC0 −0.170, MiniLM 0.292/−0.031); Fig2 ABTT sweep STS-B↑ vs SciFact↓. Output `paper/fig{1,2}_*.{pdf,png}`.
- **Related work** ditulis (koreksi hormat: Gao/Ethayarajh/Mu/Li/Su/Timkey/Rudman/SimCSE).
- **Sisa sebelum submit** (lihat TODO di draft + §11 Reproducibility): author/affiliation; **verifikasi BibTeX arXiv ID/DOI** (belum dicek — JANGAN trust tanpa verifikasi, pelajaran DeepSeek); opsional E5/BGE non-SBERT-family untuk caveat "satu keluarga model"; opsional #13b hard-negative mining.

Build PDF: `cd paper && pdflatex retrievability && pdflatex retrievability`. Regen figures: `cd experiments && uv run python make_figures.py`.

### Rencana venue (target: Scopus-indexed, gratis/no-APC, Q bebas — per permintaan user 2026-06-15)

Opsi gratis + Scopus yang terverifikasi (web search 2026-06-15):
1. **arXiv (cs.CL) DULU** — selalu; gratis, instan, cap prioritas. `paper/retrievability.tex` siap.
2. **ACL Anthology workshop** (no-APC; venue utama *ACL ter-index Scopus): fit terbaik untuk format note. Kandidat tematik: *Insights from Negative Results in NLP* (cocok dgn falsifikasi v4 + honest negatives) atau *RepL4NLP* (topik persis). Caveat: indexing Scopus paper workshop kurang konsisten dibanding main-conf.
3. **TACL** (Transactions of ACL, MIT Press) — **diamond OA, no APC, Scopus Q1, IF~10.9**. Gratis & bergengsi tapi bar jurnal: perlu ekspansi (E5/BGE, lebih banyak task). Aspirational.
4. **Jurnal model langganan (publish gratis kalau TIDAK ambil opsi OA berbayar)** — Elsevier on-topic: *Information Processing & Management* (IR), *Knowledge-Based Systems*. Konfirmasi kuartil Scopus terkini + tolak opsi OA berbayar.

HINDARI (berbayar APC, bukan "gratis"): MDPI (MAKE/Applied Sciences), IEEE Access, Elsevier *Natural Language Processing Journal* (APC ~$915). Waspada jurnal "Scopus" predator.

Implikasi scope: format note sekarang pas untuk workshop apa adanya; TACL/jurnal butuh ekspansi (tambah encoder E5/BGE = §9 caveat, mungkin task ketiga).

---

## 0. UPDATE 2026-06-11 — DISCOVERY: open question #7 TERJAWAB (spectral surgery)

Satu hari pasca-falsifikasi v4, benang #7 ("apa yang membuat embedding retrievable") diserang langsung dan **terjawab pada level mekanisme** — temuan positif pertama proyek yang defensible. Detail penuh: `wiki/log.md` entri 2026-06-11 + `wiki/concepts/retrievability-spectrum.md`. Inti:

1. **Gain "isotropi" di STS-B = fenomena 16/768 arah**: ABTT-16 in-domain == full whitening (R@1 0.8182, +10.2pp). Atribusi "isotropi" literatur salah level.
2. **Mekanisme**: top PC = sumbu cluster/genre **reliabel (ρ PC0=0.94, tertinggi) tapi anti-diskriminatif (margin hard-negative PC0 = -0.17, NEGATIF)**, between-cluster ratio 0.90. Dominasi variansinya menenggelamkan mid-spectrum (margin +0.48) tempat diskriminasi hidup.
3. **Task-dependence** (menjelaskan kontradiksi literatur): paraphrase mining → buang head; corpus retrieval (SciFact) → ABTT MERUSAK, ratakan saja: **softwhiten σ^-0.75 = 0.3408 nDCG@10 (rekor, > full whitening 0.3035)**.
4. **Korpus-spesifik**: subspace head antar korpus ~ortogonal (ratio 0.03); disosiasi ganda silang domain; ablasi koordinat (Timkey) nihil → fenomena di basis PCA in-domain, bukan koordinat universal.
5. **Reinterpretasi v4**: SIGReg = aproksimasi lossy mahal dari realokasi spektral gratis (ckpt run9 menekan subspace head baseline 45%→16%; hasil ≈ ABTT-8 gratis). Paradoks eff_rank terjawab (artefak domain pengukuran).
6. **Replikasi**: BERT + DistilBERT, STS-B + SciFact, 3 instrumen mekanistik independen. Kegagalan jujur: prediktor skalar M gagal lintas basis (Spearman -0.58) — open question #10.
7. **Sore — #9 TERJAWAB: contrastive training = learned spectral reallocation.** MiniLM+MPNet: margin head ≥ 0, dominasi top-16 45%→24-29%, post-hoc tidak menolong lagi, ρ & between-cluster head tetap tinggi → **reallocation, bukan removal**. Prinsip umum terkonfirmasi 4 encoder × 2 task: kualitas retrieval = keselarasan alokasi variansi dengan profil margin diskriminatif.
8. **Malam — #12/#13a uji kausal (W linear di atas BERT BEKU, InfoNCE)**: (a) pasangan parafrase-grade 1.1K → STS-B R@1 **0.8409 (81% gap BERT→MiniLM tertutup)**, OOD-neutral meski cond(W)=5.5e4; (b) pasangan generik wikitext-span GAGAL (≈ shuffled) → **kualitas pasangan (struktur confusable) = binding constraint, bukan kapasitas linear**; (c) pasangan judul↔abstrak unsupervised SciFact → **0.421 nDCG@10 (53% gap; +8pp di atas post-hoc terbaik)** + transfer positif ke STS-B (+4-5pp) yang tidak dimiliki PCA-stats. Kesimpulan kausal: **fitur untuk retrieval level-SBERT sudah ada di BERT beku; yang dipelajari contrastive training adalah ALOKASI**; sisa gap (~47% SciFact) = skala/diversitas pasangan, hard negatives, atau nonlinearitas (#13b/c).

Skrip: `experiments/spectral_{surgery,surgery_scifact,margin,crossdomain,headtohead,predictor,distilbert,contrastive,reallocator,realloc_scifact}.py`; data: `spectral_*.tsv`, `run_spectral_*.log` (committed). **Draft paper: `paper/draft-retrievability.md`** (semua angka terisi; tinggal figures + related work + LaTeX). Open questions: #7 ✅ #9 ✅ #12 ✅(sebagian) #13a ✅; tersisa #10 (prediktor lintas-basis), #11 (jembatan generatif manifesto §4), #13b/c (sisa gap corpus-retrieval), #8 (lossy-vs-invertible, diperkaya data poin baru).

---

## 1. State per 2026-06-10 (sesi sebelumnya) — TL;DR

**THESIS v4 (Path B) DITUTUP — FALSIFIED 2026-06-10 sore.** Kronologi satu hari penuh (detail di `wiki/log.md` dua entri terakhir):

**Pagi — dua uji kill LOLOS**: (a) isolasi kausal: λ=0 + retrieval → R@1 +0.0pp, gain murni dari SIGReg; (b) bukan artefak mean-shift: centering → cos_random 0.05 tapi R@1 -0.8pp. Multi-seed siang: efek robust +6.5pp ± 0.5pp (n=5).

**Sore — dua uji berikutnya MEMBUNUH thesis**:
1. **Fair in-domain** (`sigreg_indomain.py`, keduanya fit kalimat STS-B train): whitening post-hoc R@1 **0.818** ≥ SIGReg 0.811; Pearson 0.730 > 0.646. Whitening gratis dan lebih baik.
2. **BEIR SciFact** (`beir_eval.py`, domain shift genuine): SIGReg-wikitext nDCG@10 **0.076 vs baseline 0.165** (-8.9pp). λ=0 lebih buruk (0.047) → kerusakan = **catastrophic forgetting dari continued-training apa pun**, permanen (whitening on top hanya pulih 0.219 vs 0.304). Whitening post-hoc aman di rezim yang sama (+2.2pp transfer, +13.9pp in-domain) karena linear invertible.

**Verdict**: whitening post-hoc mendominasi SEMUA rezim → klaim "principled distribution-matching beats heuristic whitening" mati. Kill-switch manifesto dieksekusi; v4 = negative result terdokumentasi (deliverable). **Sesi berikutnya: seleksi paradigma manifesto §4**, dengan dua benang riset dasar yang lahir dari kuburan v4 (open-questions #7-8): "apa yang sebenarnya membuat embedding retrievable" (cerita isotropi literatur kemungkinan salah atribusi) dan "lossy vs invertible adaptation".

Infrastruktur yang tetap hidup: pipeline autoresearch teruji (uv, prepare/train, checkpoint via `cfg.save_path`, `posthoc_baseline.py`, `beir_eval.py` SciFact, `sigreg_indomain.py`), semua data di `results.tsv` + `run_*.log` (committed).

**Hasil kunci run 9 (arsip — angka ini NYATA tapi konteksnya sudah difalsifikasi: whitening gratis mencapai/melampaui ini in-domain, dan recipe ini merusak OOD):**

| Metric | Baseline BERT | After SIGReg | Δ |
|---|---|---|---|
| cos_random (anisotropy) | 0.77 | 0.39 | -0.38 (catatan: metrik ini didominasi komponen mean) |
| Recall@1 | 0.716 | 0.788 | +0.072 (multi-seed: +6.5pp ± 0.5) |
| STS-B Pearson | 0.592 | 0.582 | -0.010 |
| VRAM / time | - | 9GB / 5 min | (fits RTX 4080) |

---

## 2. Direktori & file penting

```
D:\documents\risetdasar\
├── HANDOFF.md                 ← baca ini pertama
├── AGENTS.md                  ← schema agent (cara kerja wiki)
├── README.md
├── raw/
│   ├── autoresearch/          (inspirasi Karpathy)
│   ├── llm-wiki.md            (inspirasi wiki pattern)
│   ├── .env.txt               ← DeepSeek API key di sini
│   └── papers/                ← 8 paper foundation di-ingest
│       ├── lecun-2022-path-ami.pdf
│       ├── ebm-tutorial-lecun-2006.pdf
│       ├── i-jepa.pdf
│       ├── v-jepa-2.pdf
│       ├── lewm.pdf            (originator SIGReg applied)
│       ├── lejepa.pdf          (originator SIGReg theory)
│       ├── llm-jepa.pdf        (parasitic text JEPA — contrast)
│       ├── data2vec.pdf        (closest prior)
│       └── lcm.pdf             (NOT ingested, backlog)
├── wiki/                      ← knowledge base LLM-maintained
│   ├── manifesto.md           ← KONSTITUSI proyek (prinsip seleksi paradigma §4-5, kill-switch)
│   ├── index.md               ← katalog
│   ├── thesis.md              ← v4.2 CLOSED-FALSIFIED (post-mortem + posisi manifesto)
│   ├── log.md                 ← kronologi lengkap (2 entri 2026-06-10 = cerita falsifikasi)
│   ├── open-questions.md      ← #7-8 = benang hidup pasca-v4
│   ├── sources/ (7 paper sources)
│   ├── concepts/ (16 concept pages; gaussian-regularization.md punya post-mortem SIGReg)
│   └── entities/ (10 entity pages)
├── consultations/             ← AI triangulation results
│   ├── consult.py             (DeepSeek API wrapper)
│   ├── prompts/001-..., 002-...
│   └── 3 saved consultation transcripts (DeepSeek ×2, Gemini ×1)
└── experiments/               ← AUTORESEARCH — Path B (ARSIP, falsified; infra reusable)
    ├── README.md
    ├── program.md             (agent instructions — header ⚠️ ARSIP)
    ├── pyproject.toml         (deps, uses PyTorch cu124 wheel)
    ├── prepare.py             (IMMUTABLE — data + tokenizer + eval STS-B/retrieval)
    ├── train.py               (default = config run 9; cfg.save_path utk checkpoint; seed fix di main())
    ├── posthoc_baseline.py    (centering/whitening baselines — uji mean-shift)
    ├── sigreg_indomain.py     (fair in-domain: SIGReg vs whitening, fit STS-B train)
    ├── beir_eval.py           (BEIR SciFact nDCG@10; download via curl, BUKAN HF datasets)
    ├── spectral_surgery.py    (2026-06-11: transform zoo + ρ spectrum + bedah ckpt SIGReg)
    ├── spectral_surgery_scifact.py / spectral_margin.py / spectral_crossdomain.py
    ├── spectral_headtohead.py / spectral_predictor.py / spectral_distilbert.py
    ├── spectral_*.tsv         (data discovery 2026-06-11 — committed)
    ├── run_spectral_*.log     (log eksperimen 2026-06-11 — committed)
    ├── results.tsv            (19 baris: run 1-10, posthoc, multi-seed, indomain, beir — committed)
    ├── run_*.log              (semua log eksperimen — committed)
    ├── runs/                  (checkpoints .pt: run9_repro_seed42, lam0_seed42 — gitignored, ada di disk)
    └── .venv/                 (uv-managed env)
```

### Cache (di luar repo)
- Data: `C:\Users\neima\.cache\sigreg-post\` (wikitext bins + stsb_dev.json + stsb_train_sentences.json + scifact.zip + scifact_corpus/queries.json)
- HF: `C:\Users\neima\.cache\huggingface\` (BERT weights + datasets)
- Memory Claude: `C:\Users\neima\.claude\projects\D--documents-risetdasar\memory\`

---

## 3. Key journey & lessons learned

### Thesis evolusi
- **v1**: "Text-JEPA exploration" (pre-consultation, vague).
- **v2**: "LeJEPA-Text from scratch pretraining" — ambisius, compute-prohibitive di RTX 4080.
- **v3**: "data2vec minus heuristics plus SIGReg" from-scratch. DeepSeek + Gemini warn fatal flaw (unstable target dynamics).
- **v4**: **PIVOT** → post-training SIGReg on pretrained BERT. Attack Gao 2019 Representation Degeneration. Compute-feasible. Working prototype ✅ (2026-04-23).
- **v4.1-4.2 (2026-06-10)**: uji kill bertingkat → **FALSIFIED & CLOSED**. Whitening post-hoc mendominasi semua rezim + catastrophic forgetting OOD. Lihat §1.

### AI triangulation penting
Dua AI konsultan memberi critique berbeda:
- **DeepSeek-R1** (via API, `consultations/consult.py`): halu LIME arxiv ID (jangan trust citation tanpa verify).
- **Gemini-Pro 2.5** (via Playwright): akurat citation, proposed PATH B pivot, warn Zipfian damage di token-level SIGReg.
- **My verification**: Gemini warning Zipfian damage **false empirically** — token-level SIGReg beri same result as pool-level. DeepSeek's "fatal flaw" correct tapi rescue-able via stop-grad.

### Technical bugs discovered & fixed
1. **HF `wikitext-103-v1` segfault di Windows** — workaround: gunakan `wikitext-2-v1` (2.4M tokens cukup untuk feasibility).
2. **HF `load_dataset` crashes when encoder on GPU** — workaround: pre-cache STS-B ke JSON via prepare.py.
3. **HF `datasets` segfault juga untuk BeIR/scifact, dan `urllib` ikut segfault (2026-06-10)** — workaround yang bekerja: download via `curl` ke file, parse zip manual (lihat `beir_eval.py`).
4. **SIGReg per-direction normalization toothless** — must use raw projections (tidak di-center/scale).
5. **SIGReg `*N` scaling = batch-dependent loss** — must drop untuk loss yang clean.
6. **⚠️ CRITICAL: Target encoder in `torch.no_grad()` block kills SIGReg gradient entirely** — fix: compute target WITH grad, `.detach()` ONLY untuk pred loss. Ini yang sempat membuat SIGReg tidak berfungsi sama sekali selama 3 runs.
7. **Seeding bug**: `torch.manual_seed` hanya di import-time → `train.cfg.seed = X` tidak efektif. Fixed: re-seed di awal `main()` (2026-06-10).
8. **bf16 training non-deterministic** — same-seed rerun memberi hasil beda (R@1 +7.2 vs +6.1pp); same-seed variance ≈ antar-seed variance. Selalu multi-seed untuk klaim delta kecil.

### Path B invariants (ARSIP — relevan hanya kalau seseorang me-revisit recipe ini)
- **Stop-grad on PRED LOSS TARGET** (via `.detach()` saat compute loss_pred) — NECESSARY untuk prevent shortcut collapse.
- **Target encoder forward WITH grad** — SIGReg gradient must flow.
- **Symmetric encoder** (same weights online + target) — no EMA.
- **Single-layer target** (last hidden) — bukan layer-averaged.
- **SIGReg raw projections** — tidak ada per-direction normalization.
- **λ=0.1 sweet spot** — higher saturates, lower insufficient.

### Disiplin metodologi untuk bet BERIKUTNYA (pelajaran termahal v4)
1. **Baseline post-hoc termurah sejak hari PERTAMA** — v4 hidup 7 minggu sebelum dibandingkan dengan whitening gratis yang ternyata menang.
2. **Eval OOD sejak awal** — gain in-domain bisa menyembunyikan kerusakan katastrofik di luar domain.
3. **Jangan percaya satu metrik proxy** — cos_random "membaik" 49% padahal didominasi komponen mean.
4. **Ablation harus pakai metrik LENGKAP yang sama** — run 8 (λ=0) tanpa retrieval eval menunda isolasi kausal 7 minggu.

---

## 4. Experimen log (results.tsv)

Status legenda: `collapsed` = total failure; `keep` = retained config; `discard` = no improvement; `GODFATHER` = validated thesis.

| # | status | stsb_Δ | cos_drop | description |
|---|---|---|---|---|
| 1 | collapsed | -0.07 | -0.23 | baseline λ schedule — classic collapse cos→0.99 |
| 2 | collapsed | -0.46 | -0.23 | removed per-dir norm — WORSE collapse cos→0.9998 |
| 3 | keep | +0.02 | -0.02 | stop-grad on target — stable but SIGReg grad=0 bug |
| 4 | discard | +0.02 | -0.02 | λ=1.0 constant — same as λ=0.1 (bug still) |
| 5 | discard | +0.02 | -0.02 | token-level SIGReg — same (bug still) |
| 6 | keep | -0.015 | **+0.347** | λ=0.5 + gradient fix — anisotropy REDUCED 0.77→0.42 |
| 7 | keep | -0.012 | **+0.375** | λ=0.1 — cos 0.77→0.39 sweet spot |
| 8 | keep | +0.013 | +0.152 | λ=0 ABLATION — confirms SIGReg load-bearing (anisotropy; TANPA retrieval eval) |
| 9 | **GODFATHER** | -0.010 | **+0.374** | λ=0.1 + retrieval eval — R@1 +7.2pp, R@5 +6.4pp, MRR +7.5pp |
| 10 | keep | +0.015 | +0.155 | λ=0 + retrieval eval (2026-06-10) — R@1 +0.0pp: isolasi kausal run 9 CONFIRMED |
| ph1-3 | baseline | - | - | post-hoc centering/whitening (`posthoc_baseline.py`, 2026-06-10) — centering R@1 -0.8pp, whiten-wikitext -2.7pp, whiten-transductive +9.9pp |
| seed1-3, 42b | keep | - | - | multi-seed run 9 — R@1 +6.5pp ± 0.5pp (n=5); bf16 non-deterministic (same-seed variance ≈ antar-seed) |
| indom1-2 | baseline/keep | - | - | fair in-domain fit STS-B train — whitening 0.818 ≥ SIGReg 0.811 (R@1); Pearson 0.730 > 0.646 |
| beir1-3 | **FALSIFIED** | - | - | SciFact nDCG@10: base 0.165; whiten-wiki 0.187; whiten-scifact 0.304; **SIGReg-wiki 0.076**; λ0-wiki 0.047; SIGReg+whiten 0.219 |

---

## 5. ~~Publication gaps untuk klaim positif v4~~ (MOOT — thesis falsified)

Gap analysis lama (BEIR MSMARCO target ≥44.0, scale, multi-base, GLUE probe, longer training) tidak relevan lagi — tidak ada klaim positif yang mau dipublikasikan. Jejaknya ada di git history commit `e0fc003`.

Yang menggantikan: kalau menulis **arXiv note negative-result** (Opsi 2 di §6), bahan yang SUDAH lengkap: ablation kausal λ=0 (run 8/10), multi-seed n=5, kontrol mean-shift (centering), fair in-domain comparison, BEIR SciFact OOD + diagnostik unrecoverability. Bahan opsional penguat: spectrum plots (overlap dengan open-questions #7), 1 base model tambahan (distilbert) untuk menunjukkan bukan keanehan BERT-base.

---

## 6. Rekomendasi sesi berikutnya (post-discovery, 2026-06-11)

~~Opsi 3 lama (kejar benang #7)~~ ✅ SELESAI 2026-06-11 — menghasilkan discovery (lihat §0).

~~Opsi A (uji #9)~~ ✅, ~~Opsi B2 (uji kausal #12 + #13a)~~ ✅ — SELESAI 2026-06-11 (lihat §0.7-0.8).

**Opsi B (recommended): selesaikan arXiv note** — draft sudah ada di `paper/draft-retrievability.md` dengan SEMUA angka terisi (6 findings + causal §7d-e). Tersisa: Figure 1 (margin/ρ/cluster spectra BERT vs MiniLM), Figure 2 (ABTT sweep STS-B vs SciFact), related work paragraf (nada hormat: koreksi atribusi Gao/Mu/Su/Timkey, bukan strawman), konversi LaTeX, cek silang semua angka vs TSV.

**Opsi B3 (opsional, memperkuat)**: #13b hard-negative mining pada wiki pairs (diagnosis kegagalan generic pairs — in-batch negatives terlalu mudah; murah, infra ada) dan/atau 1 model contrastive non-SBERT-family (E5/BGE) untuk merontokkan caveat "satu keluarga model".

**Opsi C: seleksi paradigma manifesto §4** (EBM/Hopfield/predictive-coding/sparse-coding/FF/NCA) — bisa lewat jembatan open question #11 (representasi yang menata sumbu dominannya selaras task secara native).

Urutan natural: B (menulis — momentum data masih hangat), B3 selingan murah, C sesudahnya.

---

## 7. Known gotchas & running the experiments

### Running baseline
```bash
cd D:\documents\risetdasar\experiments
uv sync                         # install deps (may take 5-10 min first time)
uv run python prepare.py        # data prep, ~5 min (one-time)
uv run python train.py          # default config, ~5 min on RTX 4080
# grep metrics:
grep -E "^val_loss|^stsb_|^r[15]_|^mrr_|^cos_random|^eff_rank" run.log
```

### Changing config quickly (for experimentation)
```bash
uv run python -u -c "
import sys; sys.path.insert(0, '.')
import train
train.cfg.max_steps = 1500
train.cfg.lambda_start = 0.1
train.cfg.lambda_end = 0.1
train.cfg.lambda_decay_frac = 0.0
train.main()
" > run_X.log 2>&1
```

### Issues
- Windows defender may flag `uv` first time — allow.
- `datasets` library segfaults on wikitext-103 DAN BeIR/scifact; `urllib` juga segfault — pakai `curl` + parse manual (lihat beir_eval.py).
- HF cache symlink warning on Windows — ignore (works fine).
- `uv run train.py` default = config run 9; set `train.cfg.save_path` untuk simpan checkpoint encoder.
- `torch.autocast` with bf16 works on RTX 4080 — ~2-3x speedup vs fp32.
- Peak VRAM ~9GB with batch 32 seq 256 (with grad on target). Fits 16GB.
- Without grad on target (run_stopgrad): peak ~3GB (half).

### Debug pattern: when collapse happens
- Check `cos_random_final` — 0.99+ = collapse.
- Check `val_loss` — going to ~0 = collapse.
- Check `pred` loss alone vs `loss` total — if pred→0 while sigreg stable → gradient flow broken.

---

## 8. Consultation budget state

- DeepSeek API: ~6700 tokens total consumed (prompt 001 + 002). Key still valid in `raw/.env.txt`.
- Gemini Pro: via Playwright, no direct API. Consult triangulasi via browser login `neimasilk@gmail.com`.
- AI ke-3: belum dipilih. User originally mentioned 3 AI untuk triangulasi.

---

## 9. Handoff prompt (satu paragraf)

> Saya lanjutkan proyek "risetdasar" — eksplorasi ML riset dasar non-LLM inspired Karpathy+LeCun (konstitusi: `wiki/manifesto.md`). **State 2026-06-11: thesis v4 falsified & ditutup (2026-06-10), TAPI benang dari kuburannya menghasilkan DISCOVERY — open question #7 terjawab**: yang membuat embedding retrievable bukan isotropi melainkan penanganan ~16 arah PC dominan in-domain yang reliabel-tapi-anti-diskriminatif (sumbu cluster/genre; margin hard-negative PC0 negatif padahal ρ tertinggi); perlakuan optimal task-dependent (paraphrase: buang head / corpus retrieval: softwhiten σ^-0.75 > full whitening, rekor SciFact 0.3408); sumbu korpus-spesifik (bukan rogue dims universal); SIGReg v4 ternyata aproksimasi lossy mahal dari realokasi spektral gratis ini. Baca `HANDOFF.md` §0, `wiki/log.md` entri 2026-06-11, `wiki/concepts/retrievability-spectrum.md`. Instrumen siap pakai: `experiments/spectral_*.py`. Kerja berikutnya (HANDOFF §6): (A) uji #9 — apakah model contrastive (sentence-transformers) sudah melakukan realokasi ini (margin head ≥ 0?) — instrumen tinggal pakai; (B) tulis arXiv note gabungan falsifikasi+mekanisme; (C) seleksi paradigma manifesto §4, bisa via jembatan #11. Konteks lama (v4, falsifikasi):

> Thesis v4 (SIGReg post-training on BERT) DITUTUP — FALSIFIED 2026-06-10 setelah hari penuh eksperimen: efek STS-B-nya nyata (kausal via ablation λ=0, robust +6.5pp ± 0.5 lintas 5 seed, bukan artefak mean-shift), TAPI whitening post-hoc mendominasi di semua rezim — in-domain whitening gratis ≥ SIGReg (R@1 0.818 vs 0.811, Pearson 0.730 vs 0.646), dan di BEIR SciFact post-training apa pun di wikitext menghancurkan retrieval via catastrophic forgetting (SIGReg 0.076, λ=0 0.047, vs baseline 0.165; whitening aman karena invertible). Baca `D:\documents\risetdasar\HANDOFF.md` untuk state lengkap, `wiki/log.md` dua entri 2026-06-10 untuk kronologi+tabel, `wiki/thesis.md` (status CLOSED-FALSIFIED) untuk post-mortem. Pilihan kerja sesi ini (HANDOFF §6): (1) mulai seleksi paradigma manifesto §4 (EBM/Hopfield/predictive-coding/sparse-coding/FF/NCA — deep study + reimplementasi kecil 2-3 kandidat); (2) tulis arXiv note negative result v4 (data lengkap di `experiments/results.tsv`); (3) kejar benang riset dasar dari kuburan v4 (`wiki/open-questions.md` #7-8): "apa yang sebenarnya membuat embedding retrievable" (spectrum plots + rogue-dimension ablation; checkpoints di `experiments/runs/`) dan "lossy vs invertible adaptation". Pelajaran proses yang wajib dibawa: bandingkan vs baseline post-hoc termurah sejak hari pertama; eval OOD sejak awal; jangan percaya satu metrik proxy (cos_random didominasi komponen mean); bf16 training non-deterministic (same-seed variance ≈ antar-seed). DeepSeek API key di `raw/.env.txt` via `consultations/consult.py`; Playwright buat Gemini Pro kalau perlu triangulasi.
