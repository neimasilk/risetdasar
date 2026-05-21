# experiments/ — SIGReg-post training (Thesis v4, Path B)

Post-training [SIGReg](https://arxiv.org/abs/2511.08544) on pretrained BERT to attack [Gao 2019 Representation Degeneration](https://arxiv.org/abs/1907.12009). Target: convert anisotropic generative representations → isotropic collapse-free for retrieval.

See [`../wiki/thesis.md`](../wiki/thesis.md) v4 for full thesis rationale (post-triangulation DeepSeek + Gemini).

## Setup

**Requirements**: RTX 4080 (16GB VRAM) or similar, Python 3.10+, [uv](https://docs.astral.sh/uv/), HuggingFace auth for dataset/model download.

```bash
# 1. uv (if not installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. deps
cd experiments
uv sync

# 3. prepare data + download bert-base-uncased (~10 min first time)
uv run prepare.py

# 4. baseline run (~90 min)
uv run train.py > run.log 2>&1
grep "^val_loss\|^stsb_\|^cos_random_\|^eff_rank_" run.log
```

## What this does

1. Loads pretrained `bert-base-uncased` (110M params, 768d).
2. Post-trains on WikiText-103 (100M tokens) with:
   - Multi-block span masking (I-JEPA style).
   - Dual encoding: full input (target) + masked input (online) via SAME encoder (symmetric, no EMA).
   - Prediction loss (Smooth L1 on masked positions).
   - **SIGReg on pooled representation** (B, D) — mean over sequence, Euclidean (NO L2-norm).
   - Large-early-λ schedule (0.5 → 0.05, cosine over first 10% steps).
3. Reports:
   - Anisotropy reduction (cos_random, effective rank).
   - STS-B Pearson (semantic similarity proxy).
   - Val loss stability.

## Files

```
program.md       — agent instructions (Karpathy-style, adapted for BERT post-training)
prepare.py       — IMMUTABLE. WikiText-103 + BERT tokenizer + eval metrics.
train.py         — Agent edits. BERT + predictor + SIGReg + training loop.
pyproject.toml   — deps (torch, transformers, datasets, scikit-learn, numpy)
runs/            — per-experiment artifacts
```

## Expected baseline behavior

For pretrained bert-base-uncased on WikiText-103:
- cos_random_base ≈ 0.3-0.5 (highly anisotropic, consistent with Ethayarajh 2019).
- eff_rank_base ≈ 0.2-0.4 (low effective rank).
- stsb_baseline ≈ 0.45-0.55 Pearson (mean pool, without post-training).

After SIGReg post-training (goal):
- cos_random_final ≈ 0.05-0.15 (much more isotropic).
- eff_rank_final ≈ 0.6-0.8.
- stsb_final ≥ stsb_baseline (no classification catastrophic drop, ideally improvement).

## Status

- [x] Scaffold (v4 post-training Path B).
- [ ] First baseline run on RTX 4080 — establish reference numbers.
- [ ] Ablation SIGReg λ=0 (confirm load-bearing).
- [ ] Ablation token-level SIGReg (confirm Gemini warning).
- [ ] λ schedule sweep.
- [ ] Alternate base models (distilbert, roberta-base, ModernBERT).
- [ ] BEIR MSMARCO linear probe (strongest thesis test).
