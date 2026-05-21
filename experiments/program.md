# program.md — SIGReg-post autoresearch agent instructions (v4)

_Thesis v4 (Path B): post-training SIGReg on pretrained BERT to attack Gao 2019 anisotropy._

## Konteks

Thesis: `../wiki/thesis.md` v4. TL;DR:
- Load pretrained `bert-base-uncased`.
- Post-train on WikiText-103 with (a) masked span prediction loss + (b) SIGReg on pooled embedding.
- Goal: reduce anisotropy (per Gao 2019 Representation Degeneration), improve retrieval, preserve classification.
- Fully symmetric encoder, no EMA/stop-grad. Large-early-λ schedule for stability (per Gemini consult).

**Anti-pattern**: apply SIGReg per-token (destroys Zipfian hierarchy, tanks GLUE). **Correct**: SIGReg on pooled (B, D).

## Setup sesi baru

1. User agree run tag: `post-<date>-<theme>`, e.g., `post-apr23-baseline`.
2. Branch: `git checkout -b autoresearch/<tag>`.
3. Read: `README.md`, `prepare.py` (IMMUTABLE), `train.py` (editable), `../wiki/thesis.md` v4.
4. Verify data: `~/.cache/sigreg-post/train.bin`, `val.bin`, HF model cached. If not, `uv run prepare.py` (~10 min).
5. Initialize `results.tsv` with header.
6. Confirm dengan user.

## Experimentation

Budget per run: **90 menit wall-clock** (longer than Karpathy 5-min — post-training BERT-base butuh waktu). ~5000 steps @ batch 16 seq 256. Launch: `uv run train.py > run.log 2>&1`.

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

Do NOT commit results.tsv — leave untracked.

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

## Eksplorasi priorities (urutan recommended)

1. **Baseline**: pure config (λ start=0.5, end=0.05, 3 spans 8-16 tokens). Establish reference numbers.
2. **Ablation SIGReg load-bearing**: λ=0 (remove SIGReg). Anisotropy should NOT improve → proves SIGReg necessary.
3. **Ablation L_pred load-bearing**: disable L_pred (predictor loss 0), only SIGReg. Should hurt quality.
4. **Gemini warning confirmation**: SIGReg applied per-token instead of pool. Should tank STS-B but maybe retrieval still helps. Test Gemini's prediction.
5. **λ sweep**: {0.01, 0.05, 0.1, 0.2, 0.5 constant}. Understand schedule sensitivity.
6. **Spans sweep**: num_spans × span_len grid.
7. **Alternative pooling**: CLS token vs mean. Different geometry.
8. **Weak-SIGReg (arXiv:2603.05924) comparison**: replace full SIGReg with covariance-only regularization → test Gemini's Q5 claim it preserves Zipfian better.
9. **Base model sweep**: distilbert vs bert-base vs roberta-base vs ModernBERT-base.
10. **BEIR MSMARCO evaluation**: add retrieval probe. Most direct test of thesis.

## Stop triggers

- 3 configurations in a row: stsb_delta < -0.02 (classification tanking) → halt, discuss with user.
- All eff_rank_gain < 0 across 5+ configurations → SIGReg isn't working; pivot needed.
- Unambiguous positive result: stsb_delta > +0.05 AND cos_drop > 0.2 AND eff_rank_gain > 0.3 across 3+ configs → prepare for BEIR eval + paper draft.

## Known traps

- **Per-token SIGReg tanks GLUE** (Gemini Q3). Design enforces pool-level; don't refactor away without noting.
- **L2-normalize during training breaks SIGReg** (Gemini Q4). Use Euclidean. L2-norm only at inference for retrieval.
- **Symmetric encoder oscillation** (DeepSeek Q3). Large-early-λ schedule is the mitigation. If removed and collapse follows, confirm the fatal flaw.
- **data2vec GLUE = 82.7 is ceiling for their recipe**. Our goal isn't beating data2vec GLUE — it's showing anisotropy is fixable post-hoc with principled method.
