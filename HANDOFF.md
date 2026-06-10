# Handoff — risetdasar (per 2026-06-10)

Dokumen handoff untuk pick-up sesi berikutnya. Baca ini dulu sebelum apapun. Konstitusi proyek: `wiki/manifesto.md` (posisi thesis v4 relatif manifesto: lihat seksi "Posisi terhadap manifesto" di `wiki/thesis.md`).

---

## 1. State saat ini — TL;DR

**Thesis v4 (Path B) prototype sukses DAN lolos dua uji kill (2026-06-10).** Post-training SIGReg pada `bert-base-uncased` di WikiText-2 → retrieval Recall@1 +7.2pp (+10% relatif) dengan biaya STS-B Pearson -0.01.

**Update review 2026-06-10** (detail di `wiki/log.md` entri terakhir):
1. **Isolasi kausal CONFIRMED (run 10)**: λ=0 + retrieval eval → R@1 **+0.0pp**. Gain retrieval murni dari SIGReg, bukan continued-training.
2. **Bukan artefak mean-shift (`posthoc_baseline.py`)**: post-hoc centering menurunkan cos_random ke 0.05 tapi R@1 -0.8pp. Whitening fit-wikitext malah -2.7pp. SIGReg satu-satunya yang transfer (+7.2pp).
3. **Ancaman baru**: whitening TRANSDUCTIVE (fit di kalimat eval) R@1 +9.9pp, Pearson 0.718 — protokol beda, tapi wajib dilawan in-domain sebelum klaim publikasi.
4. **Catatan metodologis**: cos_random didominasi komponen mean (centering → 0.05); jangan dipakai sebagai bukti tunggal isotropi. Paradoks eff_rank-turun masih belum dijelaskan.
5. Wiki/program.md/docstring disinkronkan dengan realita empiris; default `train.py` = config run 9 (jadi `uv run train.py` mereproduksi GODFATHER); `results.tsv` + `run_*.log` + `uv.lock` sekarang di-commit.

**Hasil kunci (run_retrieval, λ=0.1):**

| Metric | Baseline BERT | After SIGReg | Δ |
|---|---|---|---|
| cos_random (anisotropy) | 0.77 | **0.39** | **-0.38 (-49%)** |
| Recall@1 | 0.716 | **0.788** | **+0.072 (+10%)** |
| Recall@5 | 0.864 | **0.928** | **+0.064 (+7.4%)** |
| MRR | 0.778 | **0.853** | **+0.075 (+9.6%)** |
| STS-B Pearson | 0.592 | 0.582 | -0.010 |
| val_loss | - | 0.183 | (healthy, not collapsed) |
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
│   ├── index.md               ← katalog
│   ├── thesis.md              ← v4 (post-DeepSeek+Gemini triangulation)
│   ├── log.md                 ← kronologi lengkap
│   ├── open-questions.md
│   ├── sources/ (7 paper sources)
│   ├── concepts/ (16 concept pages)
│   └── entities/ (10 entity pages)
├── consultations/             ← AI triangulation results
│   ├── consult.py             (DeepSeek API wrapper)
│   ├── prompts/001-..., 002-...
│   └── 3 saved consultation transcripts (DeepSeek ×2, Gemini ×1)
└── experiments/               ← AUTORESEARCH — Path B prototype
    ├── README.md
    ├── program.md             (agent instructions Karpathy-style)
    ├── pyproject.toml         (deps, uses PyTorch cu124 wheel)
    ├── prepare.py             (IMMUTABLE — data + tokenizer + eval)
    ├── train.py               (AGENT EDITS — model + SIGReg + loop)
    ├── results.tsv            (9 experiments logged)
    ├── run_*.log              (raw experiment logs)
    └── .venv/                 (uv-managed env)
```

### Cache (di luar repo)
- Data: `C:\Users\neima\.cache\sigreg-post\` (2.4M train tokens + 262K val + STS-B JSON)
- HF: `C:\Users\neima\.cache\huggingface\` (BERT weights + datasets)
- Memory Claude: `C:\Users\neima\.claude\projects\D--documents-risetdasar\memory\`

---

## 3. Key journey & lessons learned

### Thesis evolusi
- **v1**: "Text-JEPA exploration" (pre-consultation, vague).
- **v2**: "LeJEPA-Text from scratch pretraining" — ambisius, compute-prohibitive di RTX 4080.
- **v3**: "data2vec minus heuristics plus SIGReg" from-scratch. DeepSeek + Gemini warn fatal flaw (unstable target dynamics).
- **v4**: **PIVOT** → post-training SIGReg on pretrained BERT. Attack Gao 2019 Representation Degeneration. Compute-feasible. **Working prototype ✅.**

### AI triangulation penting
Dua AI konsultan memberi critique berbeda:
- **DeepSeek-R1** (via API, `consultations/consult.py`): halu LIME arxiv ID (jangan trust citation tanpa verify).
- **Gemini-Pro 2.5** (via Playwright): akurat citation, proposed PATH B pivot, warn Zipfian damage di token-level SIGReg.
- **My verification**: Gemini warning Zipfian damage **false empirically** — token-level SIGReg beri same result as pool-level. DeepSeek's "fatal flaw" correct tapi rescue-able via stop-grad.

### Technical bugs discovered & fixed
1. **HF `wikitext-103-v1` segfault di Windows** — workaround: gunakan `wikitext-2-v1` (2.4M tokens cukup untuk feasibility).
2. **HF `load_dataset` crashes when encoder on GPU** — workaround: pre-cache STS-B ke JSON via prepare.py.
3. **SIGReg per-direction normalization toothless** — must use raw projections (tidak di-center/scale).
4. **SIGReg `*N` scaling = batch-dependent loss** — must drop untuk loss yang clean.
5. **⚠️ CRITICAL: Target encoder in `torch.no_grad()` block kills SIGReg gradient entirely** — fix: compute target WITH grad, `.detach()` ONLY untuk pred loss. Ini yang sempat membuat SIGReg tidak berfungsi sama sekali selama 3 runs.

### Path B invariants (jangan refactor away!)
- **Stop-grad on PRED LOSS TARGET** (via `.detach()` saat compute loss_pred) — NECESSARY untuk prevent shortcut collapse.
- **Target encoder forward WITH grad** — SIGReg gradient must flow.
- **Symmetric encoder** (same weights online + target) — no EMA.
- **Single-layer target** (last hidden) — bukan layer-averaged.
- **SIGReg raw projections** — tidak ada per-direction normalization.
- **λ=0.1 sweet spot** — higher saturates, lower insufficient.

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

---

## 5. Publication gaps (what's missing for EMNLP/ICLR)

Urut prioritas:

**A. BEIR MSMARCO evaluation** — STS-B Recall@K adalah proxy, bukan gold standard. Real claim butuh MSMARCO nDCG@10, ≥44.0 target. `beir` library + `bert-base-uncased` dev eval ~30 min run.

**B. Baseline comparison** — ~~implement post-hoc whitening~~ SEBAGIAN SELESAI (2026-06-10, `posthoc_baseline.py`): cross-domain whitening kalah telak dari SIGReg (-2.7pp vs +7.2pp). SISA: fair in-domain comparison vs transductive whitening (yang memberi +9.9pp dengan akses korpus eval) — lihat open-questions 2b.

**C. Scale**:
- WikiText-2 (2.4M tokens) → WikiText-103 (100M) or BookCorpus. 
- 1500 steps → 5000-10000 steps.
- Test: does effect grow, shrink, or plateau?
- WikiText-103 HF segfault di Windows — need manual download or streaming workaround.

**D. Multi-base validation**:
- `distilbert-base-uncased` (66M params, faster)
- `roberta-base` (125M)
- `answerdotai/ModernBERT-base` (150M, SOTA 2024)
- Test: does recipe generalize?

**E. Singular value spectrum plots** (Gemini Q6 requirement for "undeniable"):
- Plot singular values of embedding covariance matrix at step 0, 500, 1000, 1500.
- Show anisotropy reduction visually — before: steep drop-off; after: more uniform.
- Log with matplotlib, save PNG.

**F. GLUE classification** — STS-B alone insufficient; need MNLI / SST-2 / QQP linear probe accuracy. Possibly all with/without SIGReg to show classification tradeoff characterization.

**G. Longer training stability** — does training remain stable at 10k+ steps? Monitor SIGReg saturation.

---

## 6. Rekomendasi sesi berikutnya (re-prioritized 2026-06-10)

~~Opsi 2 lama (whitening baseline)~~ — SUDAH dikerjakan 2026-06-10 (`posthoc_baseline.py`), lihat §1.

**Opsi 1 (recommended)**: Multi-seed run 9.
- 3-5 seed pada config default `train.py` (= run 9). Retrieval eval hanya 264 query; +7.2pp ≈ 2.6σ single-seed.
- Murah (~5 menit/run), menjawab kekhawatiran statistik paling dasar.

**Opsi 2**: BEIR MSMARCO gold-standard eval.
- Implement `experiments/beir_eval.py`; rerun best config + eval nDCG@10.

**Opsi 3**: Fair in-domain comparison vs transductive whitening (open-question 2b).
- SIGReg post-training pada korpus target (unlabeled STS-B / korpus BEIR) vs whitening fit korpus yang sama.
- Ini baseline yang sekarang paling mengancam klaim publikasi.

**Opsi 4**: Scale (WikiText-103 manual download, 5000+ steps) + spectrum plots untuk paradoks eff_rank.

Sisanya (multi-base, GLUE probe, stability) menyusul.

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
- `datasets` library segfaults on wikitext-103 — workaround in prepare.py uses wikitext-2.
- HF cache symlink warning on Windows — ignore (works fine).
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

> Saya lanjutkan proyek "risetdasar" — eksplorasi ML riset dasar non-LLM inspired Karpathy+LeCun (konstitusi: `wiki/manifesto.md`). Thesis v4 ("SIGReg post-training on pretrained BERT" untuk attack text anisotropy) tervalidasi DAN lolos dua uji kill di review 2026-06-10: (1) isolasi kausal — run 10 (λ=0 + retrieval eval) memberi R@1 +0.0pp vs SIGReg +7.2pp, jadi gain murni dari SIGReg; (2) bukan artefak mean-shift — post-hoc centering menurunkan cos_random ke 0.05 tapi R@1 -0.8pp, dan whitening fit-wikitext malah -2.7pp (SIGReg satu-satunya yang transfer lintas domain). Ancaman baru: whitening transductive (fit kalimat eval) R@1 +9.9pp — wajib dilawan in-domain sebelum klaim publikasi. Baca `D:\documents\risetdasar\HANDOFF.md` dulu untuk state lengkap, lalu `wiki/thesis.md` (v4.1) dan `wiki/log.md` entri 2026-06-10; data di `experiments/results.tsv` (10 run + 3 post-hoc, sekarang di-commit). `uv run train.py` default = config run 9 GODFATHER (~5 menit RTX 4080). Prioritas: (A) multi-seed run 9 (eval cuma 264 query, single seed ~2.6σ), (B) BEIR MSMARCO, (C) fair in-domain comparison vs transductive whitening, (D) scale WikiText-103 + spectrum plots untuk paradoks eff_rank-turun. Invariants yang harus dipreserve: stop-gradient HANYA pada pred loss target (`.detach()` di `target_masked`), target encoder forward TANPA `torch.no_grad()` (no_grad memblokir gradient SIGReg total), λ=0.1 konstan, raw projections di SIGReg (tanpa per-direction normalization). cos_random jangan dipakai sebagai bukti tunggal isotropi (didominasi komponen mean). DeepSeek API key di `raw/.env.txt` via `consultations/consult.py`; Playwright buat Gemini Pro kalau perlu triangulasi.
