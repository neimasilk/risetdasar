---
type: thesis
created: 2026-04-23
updated: 2026-04-23
status: draft-4 (PIVOT — post-training approach per Gemini Q7 recommendation)
---

# Thesis kerja

_Updated setiap ingest/konsultasi/eksperimen yang menggoyang. North star untuk desain eksperimen._

## TL;DR (v4)

**"SIGReg-post"** = apply SIGReg as **post-training procedure** on pretrained BERT-class encoder to **transform anisotropic generative representations into isotropic collapse-free representations**. Attack Gao 2019 "Representation Degeneration Problem" with principled distribution-matching fix.

**NOT from-scratch pretraining** (that was v3, pivoted). Use existing BERT-base / ModernBERT-base as starting point.

**Contribution claim**: first application of provable distribution-matching regularizer (SIGReg from LeJEPA) to text encoder post-training. Demonstrates text anisotropy is solvable via principled method, not heuristic whitening (BERT-flow, SimCSE).

## Why pivot from v3 (from-scratch)

Triangulation from DeepSeek-R1 + Gemini-Pro 2.5:
1. **Compute reality**: RTX 4080 16GB × 3 months ≈ 1 PFLOP-day. data2vec-text used 16 GPUs × 400K steps. Matching-compute "from-scratch" = weeks of λ tuning vs catastrophic oscillation.
2. **Optimization flaw real** (both consultants agree): symmetric encoder without EMA → target dynamics oscillation.
3. **Gemini's Q7 alternative**: take pretrained base, apply post-training SIGReg → attack anisotropy directly. Compute-trivial in comparison.
4. **Theoretical payoff larger**: attacking known-hard problem (Gao 2019) with principled fix > "remove EMA from data2vec".

## Hypothesis (v4)

**H**: Applying SIGReg as post-training regularizer on a pretrained BERT-class encoder, with a simultaneous masked span prediction loss, will produce a new encoder whose representations are:
- (A) Significantly more isotropic (lower average cosine similarity between random sentence pairs, higher effective rank).
- (B) Better at retrieval (BEIR MSMARCO nDCG@10 improvement over base).
- (C) Competitive on classification (GLUE within 1% of base).
- All while converging in **≤ 24 hours on single RTX 4080**.

**Falsification**:
1. Anisotropy metric does not improve (effective rank stays similar, cosine sim between random pairs stays high).
2. Retrieval performance does not improve (≤ base model nDCG@10).
3. Classification performance catastrophically drops (>3% GLUE drop).
4. Training collapses (representations go to zero or constant).

## Methodology

### Base model
Default: `bert-base-uncased` (110M params, 768d, 12 layers). Fallback if ModernBERT-base not accessible. ModernBERT-base preferred (~150M, SOTA encoder 2024) if HF available.

### Post-training objective
```
L = L_pred + λ · SIGReg(pooled(Z))
```

- **L_pred**: Smooth L1 at masked span positions. Target = full-input encoded representation; online = masked-input encoded representation. Predictor = small 2-layer MLP on top of encoder output.
- **SIGReg** applied on **POOLED representation only** (mean over sequence tokens, single (B, D) tensor per batch). Per Gemini consultation: applying SIGReg per-token destroys Zipfian hierarchy, tanks GLUE.
- **Euclidean space, NO L2-norm during training**. L2-norm only at inference for cosine retrieval. Avoids Gemini's "spherical SIGReg impossibility".
- **Fully symmetric encoder** (online = target weights). NO EMA, NO stop-gradient.
- **λ schedule**: λ = 0.5 first 10% steps (large-early-λ rescue per Gemini), decay cosine to 0.05.

### Masking
Multi-block span masking (I-JEPA style):
- 2-4 target spans per sequence.
- Span length 10-20 tokens.
- Context = rest of sequence minus overlapping regions.
- Masked positions replaced with `[MASK]` token embedding.

### Data
- Post-training corpus: **WikiText-103** (100M tokens, clean, readily available via HF datasets).
- Tokenizer: same as base model (bert-base-uncased tokenizer).
- Sequence length: 256 (fit batch 16-32 in RTX 4080).

### Evaluation
1. **Anisotropy metrics** (primary, label-free):
   - Average cosine similarity between random pairs of [CLS] or mean-pooled embeddings. Lower = more isotropic.
   - Effective rank via spectrum entropy of embedding covariance.
   - Singular value spectrum plot at step 0, 1k, 5k, 10k.
2. **Linear probe GLUE subset** (SST-2, STS-B, MNLI): quick signal.
3. **BEIR MSMARCO linear probe**: retrieval quality (nDCG@10).

### Success bars
- Anisotropy: effective rank ratio ≥ 0.7 (from likely ~0.3-0.5 for base BERT mid-layers).
- Retrieval: ≥ 5% improvement over base BERT on MSMARCO nDCG@10.
- Classification: within 1% of base GLUE avg.
- Training: ≤ 24 hours on RTX 4080, no collapse observed.

## Sub-theses

**S1 (Feasibility, 2 weeks)**: post-training converges stably on WikiText-103 with pool-level SIGReg + large-early-λ schedule. Anisotropy metrics improve monotonically. No collapse.

**S2 (Downstream, 3-4 weeks)**: improved anisotropy translates to:
- MSMARCO linear probe nDCG@10 improvement ≥ 5% vs base.
- GLUE linear probe within 1% of base.

**S3 (Ablation, 4-5 weeks, for publication strength)**:
- Remove SIGReg (λ=0) → should re-introduce anisotropy / not improve retrieval. Confirms SIGReg load-bearing.
- Remove L_pred (only SIGReg + token MLM) → should NOT improve retrieval. Shows representation prediction signal matters.
- Replace SIGReg with Weak-SIGReg (Gemini alternative, covariance-only) → may preserve Zipfian better. Test Gemini's prediction.
- Apply to different base models (distilbert, roberta-base, ModernBERT-base) → generality of method.

**S4 (Stretch, optional)**: derive Beta-CF for Uniform-on-sphere, implement true Spherical-SIGReg with L2-normalized training. Compare vs un-normed Euclidean SIGReg. Major theoretical contribution if works — but pragmatically, unnormalized version likely sufficient for publication.

## Fatal flaws to monitor

Per triangulated consultation:

**F1 (Gemini warning — primary)**: forcing isotropy destroys Zipfian hierarchy, tanks classification. **Mitigation**: pool-level SIGReg only (already in design). Monitor: GLUE gap vs base. If >2% drop, pull back.

**F2 (DeepSeek — secondary)**: symmetric encoder target oscillation. **Mitigation**: pretrained initialization means encoder already in good local optimum; post-training drift is smaller than from-scratch. Plus large-early-λ schedule. Monitor: validation loss smoothness, representation drift metric between steps.

**F3**: SIGReg not load-bearing — maybe just the prediction loss alone is what drives representation change. **Mitigation**: explicit ablation (S3 plan) with λ=0.

## Publication strategy

Venue target (per Gemini consult):
- **ICLR / NeurIPS**: theoretical-architectural contribution (removing need for heuristic whitening, principled distribution matching for text).
- Not ACL/EMNLP (biased to massive LLM empirical results).

Required for "undeniable":
- Singular value spectrum plots showing anisotropy reduction over training.
- Ablation showing SIGReg load-bearing.
- Comparison vs SimCSE whitening, BERT-flow as baselines for anisotropy-reduction methods.
- Retrieval improvement on multiple BEIR tasks (not just MSMARCO).

## Komitmen

1. **Pool-level SIGReg only**. Per Gemini: token-level tanks classification.
2. **No L2-norm during training**. Keep Euclidean, avoid Beta-CF derivation.
3. **Large-early-λ schedule**. Per Gemini rescue prescription.
4. **Ablation discipline**: every "SIGReg helped" claim must be tested with λ=0.
5. **In-domain vs transfer is moot here** — we ARE doing in-domain post-training on WikiText-103.

## Eksekusi — RTX 4080 budget

- Post-training `bert-base-uncased` on WikiText-103, batch 16 seq 256, AdamW lr=1e-5.
- Single epoch ≈ 100M tokens / (16 × 256) ≈ 25k steps.
- At ~2 steps/sec on RTX 4080 = ~3.5 hours per epoch.
- 2-3 epochs = 7-10 hours = feasible single run.
- Per configuration: 7-10h run + evaluation.
- Per day: 2-3 configurations.
- 3 months = ~180 configurations possible — ample room for ablations.

## Riwayat revisi

- **v0-v2 (2026-04-23 early-mid)**: pre-consultation drafts.
- **v3 (2026-04-23 late)**: from-scratch LeJEPA-Text = "data2vec minus heuristics plus SIGReg". Post-DeepSeek consult.
- **v4 (2026-04-23, this)**: **PIVOT**. Post-training Spherical-SIGReg on pretrained base per Gemini Q7. Avoid Beta-CF derivation via Euclidean training. Pool-level SIGReg. Large-early-λ schedule. Attack Gao 2019 anisotropy directly. More compute-feasible + theoretically stronger contribution.
