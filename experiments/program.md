# program.md — SIGReg-post autoresearch agent instructions (v4)

> **⚠️ ARSIP — Path B DITUTUP (FALSIFIED) 2026-06-10.** Whitening post-hoc mendominasi semua rezim + catastrophic forgetting OOD (BEIR SciFact). Jangan lanjutkan loop ini. Lihat `wiki/thesis.md` (post-mortem) dan `wiki/log.md`. Infrastruktur (prepare/train/posthoc_baseline/beir_eval/sigreg_indomain) reusable untuk program berikutnya.

_Thesis v4 (Path B): post-training SIGReg on pretrained BERT to attack Gao 2019 anisotropy._

## Konteks

Thesis: `../wiki/thesis.md` v4. TL;DR:
- Load pretrained `bert-base-uncased`.
- Post-train on WikiText-2 (103 segfault di Windows) with (a) masked span prediction loss + (b) SIGReg token-level pada target hidden.
- Goal: reduce anisotropy (per Gao 2019 Representation Degeneration), improve retrieval, preserve classification.
- Symmetric encoder weights, no EMA. **Stop-grad (.detach()) HANYA pada target pred loss**; target forward HARUS dengan grad (no_grad memblokir gradient SIGReg total — bug run 3-5). λ=0.1 konstan.

**Invariants empiris (run 1-9, JANGAN refactor away)**: lihat HANDOFF.md §3. Per-token SIGReg OK (warning Gemini false empiris); per-direction normalization toothless; λ schedule besar-awal justru collapse.

## Setup sesi baru

1. User agree run tag: `post-<date>-<theme>`, e.g., `post-apr23-baseline`.
2. Branch: `git checkout -b autoresearch/<tag>`.
3. Read: `README.md`, `prepare.py` (IMMUTABLE), `train.py` (editable), `../wiki/thesis.md` v4.
4. Verify data: `~/.cache/sigreg-post/train.bin`, `val.bin`, HF model cached. If not, `uv run prepare.py` (~10 min).
5. Initialize `results.tsv` with header.
6. Confirm dengan user.

## Experimentation

Budget per run: default config (run-9 GODFATHER: 1500 steps @ batch 32 seq 256) ≈ **5-6 menit di RTX 4080**. Budget hard-cap 30 menit. Launch: `uv run train.py > run.log 2>&1`.

### What CAN be edited in train.py

- `Config` dataclass: semua hyperparameters.
- `sigreg_loss` formulation (distribution target, normalization).
- Masking strategy (num spans, span length).
- `compute_loss` — where SIGReg is applied (pooled vs CLS vs other pooling).
- Predictor architecture.
- Lambda schedule.
- Different base models: `"bert-base-uncased"`, `"distilbert-base-uncased"`, `"roberta-base"`, `"answerdotai/ModernBERT-base"`.

### What CANNOT be edited

- `prepare.py` — IMMUTABLE.
- Evaluation metric definitions (`compute_anisotropy`, `eval_sts_b`).
- Fixed constants in `prepare.py` (MAX_SEQ_LEN, BASE_MODEL tokenizer, etc).
- Ablation discipline: every claim of "improvement" requires ablation (e.g., λ=0 to prove SIGReg load-bearing).

## Metrics

**Primary (label-free)**:
- `cos_random_*`: avg cosine similarity between random pooled embeddings. **Lower = more isotropic.**
- `eff_rank_*`: effective rank / hidden_dim. **Higher = more spread out.**
- `val_loss`: Smooth L1 on masked positions — must not diverge.

**Secondary (light labeled)**:
- `stsb`: STS-B Pearson correlation. Quick semantic signal.

**Evaluation pattern**: measure **baseline** (pretrained, no post-train) vs **final** (after post-train). Report **deltas**. The story is:
- cos_random ↓ (more isotropic) = good.
- eff_rank ↑ (more spread) = good.
- stsb: should NOT drop significantly (>2% Pearson). Ideally slight improvement via isotropy benefits for semantic similarity.

## Output format (standard)

```
---
val_loss:           0.123456
training_seconds:   5200.3
peak_vram_gb:       12.4
stsb_baseline:      0.4800
stsb_final:         0.5100
stsb_delta:         0.0300
cos_random_base:    0.3400
cos_random_final:   0.0800
eff_rank_base:      0.3800
eff_rank_final:     0.7200
num_steps:          5000
num_params_M:       112.5
```

Extract via: `grep "^val_loss\|^stsb_\|^cos_random_\|^eff_rank_\|^peak_vram_gb" run.log`.

## results.tsv format

Tab-separated. Header:
```
commit	stsb_delta	cos_drop	eff_rank_gain	val_loss	vram_gb	status	description
```

`cos_drop` = baseline cos_random − final cos_random (positive = isotropy improved).
`eff_rank_gain` = final − baseline (positive = good).

Status: `keep` / `discard` / `crash` / `collapsed`.

Example:
```
commit	stsb_delta	cos_drop	eff_rank_gain	val_loss	vram_gb	status	description
a1b2c3d	+0.030	+0.260	+0.340	0.085	12.4	keep	baseline lambda=0.05 with 0.5 early schedule
b2c3d4e	-0.020	+0.300	+0.280	0.090	12.4	discard	token-level SIGReg (confirms Gemini warning)
c3d4e5f	+0.040	+0.250	+0.350	0.080	12.5	keep	add distilbert comparison
d4e5f6g	+0.000	-0.010	-0.005	0.084	12.4	discard	lambda=0 ablation (confirms SIGReg load-bearing)
```

results.tsv dan run_*.log DI-COMMIT (sejak review 2026-06-10) — bukti eksperimen adalah data, jangan biarkan untracked.

## Experiment loop

```
LOOP FOREVER:
1. git state check.
2. Edit train.py with an experimental hypothesis.
3. git commit.
4. uv run train.py > run.log 2>&1
5. grep metrics.
6. Interpret: isotropy improved? stsb preserved? no collapse?
7. Record results.tsv.
8. If stsb_delta ≥ 0 AND cos_drop > 0.05 AND eff_rank_gain > 0.05 → keep branch.
9. Else → git reset HARD.
```

**Timeout**: 100 min (90 budget + eval overhead). Kill after.

**Crash**: typo → fix. OOM → reduce batch_size. Fundamental issue → skip.

**COLLAPSED** status criteria:
- eff_rank_final < 0.1 (rank crashed).
- cos_random_final > 0.95 (embeddings collapsed together).
- val_loss NaN or negative.

## Eksplorasi priorities (re-prioritized 2026-06-10 post-review)

Selesai (run 1-9): baseline, λ sweep kasar (0 / 0.1 / 0.5 / 1.0), token-vs-pool, gradient-flow debugging, retrieval eval.

1. **Isolasi kausal**: rerun λ=0 DENGAN retrieval eval (run 8 tidak punya R@K) — apakah gain retrieval benar dari SIGReg, bukan continued-training? (dikerjakan 2026-06-10)
2. **Post-hoc baseline**: `posthoc_baseline.py` — mean-centering + whitening tanpa training. Kalau centering saja ≈ SIGReg, thesis runtuh. (dikerjakan 2026-06-10)
3. **Multi-seed**: 3-5 seed pada config run 9 — retrieval eval hanya 264 query, +7.2pp ≈ 2.6σ single seed.
4. **BEIR MSMARCO evaluation**: gold-standard retrieval. Most direct test of thesis.
5. **Mekanisme eff_rank**: kenapa eff_rank TURUN (0.067→0.040) padahal target N(0,σ²I)? Singular value spectrum plots (Gemini Q6).
6. **Ablation L_pred load-bearing**: disable L_pred, only SIGReg.
7. **Scale**: WikiText-103 (manual download / streaming), 5000+ steps.
8. **Base model sweep**: distilbert vs bert-base vs roberta-base vs ModernBERT-base.
9. **Weak-SIGReg (arXiv:2603.05924) comparison**: covariance-only regularization.
10. **GLUE linear probe** (MNLI, SST-2, QQP) — classification tradeoff characterization.

## Stop triggers

- 3 configurations in a row: stsb_delta < -0.02 (classification tanking) → halt, discuss with user.
- All eff_rank_gain < 0 across 5+ configurations → SIGReg isn't working; pivot needed.
- Unambiguous positive result: stsb_delta > +0.05 AND cos_drop > 0.2 AND eff_rank_gain > 0.3 across 3+ configs → prepare for BEIR eval + paper draft.

## Known traps (updated empiris 2026-04-23 / 2026-06-10)

- **`torch.no_grad()` pada target forward memblokir gradient SIGReg TOTAL** — bug paling berbahaya, 3 run gagal terdeteksi. Target forward dengan grad; `.detach()` hanya di `target_masked` untuk pred loss.
- **Per-direction normalization di SIGReg = toothless** — statistik jadi scale-invariant, cone-collapse lolos test. Raw projections.
- ~~Per-token SIGReg tanks GLUE (Gemini Q3)~~ — empiris FALSE (run 5-7): token-level ≈ pool-level.
- ~~Large-early-λ schedule sebagai mitigasi oscillation~~ — empiris justru collapse (run 1-2); mitigasi yang benar adalah stop-grad pada pred target. λ=0.1 konstan.
- **L2-normalize during training breaks SIGReg** (Gemini Q4). Use Euclidean. L2-norm only at inference for retrieval.
- **`cos_random` bisa turun karena mean-shrinking saja** — bukan bukti isotropi genuine; selalu cek eff_rank + bandingkan vs post-hoc centering (review 2026-06-10).
- **data2vec GLUE = 82.7 is ceiling for their recipe**. Our goal isn't beating data2vec GLUE — it's showing anisotropy is fixable post-hoc with principled method.
