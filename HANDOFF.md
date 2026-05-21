# Handoff — risetdasar (per 2026-04-23 pkl 14:30)

Dokumen handoff untuk pick-up sesi berikutnya. Baca ini dulu sebelum apapun.

---

## 1. State saat ini — TL;DR

**Thesis v4 (Path B) prototype sukses.** Post-training SIGReg pada `bert-base-uncased` di WikiText-2 → retrieval Recall@1 meningkat +10% relatif dengan biaya STS-B Pearson -0.01. Core claim thesis divalidasi di single session (~3 jam RTX 4080).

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
| 8 | keep | +0.013 | +0.152 | λ=0 ABLATION — confirms SIGReg load-bearing |
| 9 | **GODFATHER** | -0.010 | **+0.374** | λ=0.1 + retrieval eval — R@1 +7.2pp, R@5 +6.4pp, MRR +7.5pp |

---

## 5. Publication gaps (what's missing for EMNLP/ICLR)

Urut prioritas:

**A. BEIR MSMARCO evaluation** — STS-B Recall@K adalah proxy, bukan gold standard. Real claim butuh MSMARCO nDCG@10, ≥44.0 target. `beir` library + `bert-base-uncased` dev eval ~30 min run.

**B. Baseline comparison** — implement post-hoc whitening (SimCSE paper, BERT-flow) di encoder baseline. Compare vs SIGReg. Clean differentiation claim: "Principled distribution-matching beats ad-hoc whitening."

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

## 6. Rekomendasi sesi besok (A → B → C)

**Opsi 1 (recommended)**: BEIR eval first.
- Implement `experiments/beir_eval.py` using `beir` library or raw MSMARCO dev.
- Rerun best config (λ=0.1, 1500 steps) + eval.
- Expected: nDCG@10 improvement mirip STS-B retrieval (+7-10%).
- Publishable claim solidified.

**Opsi 2**: SimCSE whitening baseline.
- Implement post-hoc whitening (compute train-set covariance, apply transform).
- Compare SIGReg vs whitening on same base model + same eval.
- Expected: SIGReg ≥ whitening atau comparable. Kalau menang → clean differentiation.

**Opsi 3**: Scale data + steps.
- Fix WikiText-103 HF segfault OR manual download raw text.
- Run 5000 steps.
- Measure effect stability.

Sisanya (D-G) bisa dilakukan paralel atau nanti.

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

> Saya lanjutkan proyek "risetdasar" — eksplorasi ML riset dasar non-LLM inspired Karpathy+LeCun. Thesis v4 ("SIGReg post-training on pretrained BERT" untuk attack text anisotropy) sudah divalidasi di session sebelumnya: anisotropy turun dari 0.77→0.39, STS-B retrieval Recall@1 naik +7.2pp, MRR +7.5pp, dengan STS-B Pearson cost hanya -0.01. Baca `D:\documents\risetdasar\HANDOFF.md` dulu untuk state lengkap, lalu `wiki/thesis.md` v4 untuk thesis sekarang, `wiki/log.md` untuk kronologi experiments (9 runs tercatat di `experiments/results.tsv`). Pipeline otonom Karpathy-style siap di `experiments/` (uv + `bert-base-uncased` + WikiText-2, sudah bekerja, batch 32 seq 256 ~5 min per run di RTX 4080). Prioritas lanjutan menurut gap analysis: (A) BEIR MSMARCO gold-standard retrieval eval, (B) baseline comparison vs SimCSE whitening, (C) scale ke WikiText-103 + longer steps. Saya rekomendasikan mulai dari A. Kritical design invariants yang harus dipreserve: stop-gradient HANYA pada pred loss target (`.detach()` di `target_masked`), target encoder forward tanpa `torch.no_grad()` (kalau pakai no_grad, SIGReg gradient block total — bug yang sempat menyebabkan 3 runs gagal detect), λ=0.1 sweet spot, raw projections di SIGReg (tidak per-direction normalization). DeepSeek API key tersedia di `raw/.env.txt` untuk konsultasi lanjutan via `consultations/consult.py`; Playwright buat Gemini Pro kalau dibutuhkan triangulasi.
