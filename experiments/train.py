"""
train.py — SIGReg post-training on pretrained BERT. Thesis v4 (Path B).

Design EMPIRIS (post run 1-9, 2026-04-23 — lihat HANDOFF.md "Path B invariants"):
- Start from pretrained `bert-base-uncased` (not from scratch).
- Post-train on WikiText-2 (103 segfaults di Windows; lihat prepare.py) dengan:
  * Multi-block span masking (I-JEPA style)
  * L_pred = Smooth L1 at masked positions (target = full-input encoded; online = masked-input encoded)
  * L_sigreg = SIGReg TOKEN-LEVEL pada target_hidden (Gemini's Zipfian warning terbukti false empiris)
  * λ = 0.1 KONSTAN (sweet spot run 7/9; schedule 0.5→0.05 awal menyebabkan collapse di run 1-2)
  * Symmetric encoder weights, NO EMA — TAPI stop-grad (.detach()) HANYA pada target pred loss.
    JANGAN bungkus target forward dengan torch.no_grad() — itu memblokir gradient SIGReg total
    (bug yang membuat run 3-5 gagal terdeteksi).
  * SIGReg raw projections — TANPA per-direction normalization (normalisasi = toothless, run 1-2)
  * Euclidean space (NO L2-norm during training)
  * Predictor: small 2-layer MLP on encoder output

Default Config = config run 9 "GODFATHER" (results.tsv) — `uv run train.py` mereproduksi run itu.

Agent edits THIS file. See program.md for exploration priorities.
"""
import math
import time
import json
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

import prepare


# ---------- Hyperparameters (agent edits these) ----------
@dataclass
class Config:
    base_model: str = "bert-base-uncased"
    # masking (I-JEPA style multi-block span)
    num_spans: int = 3
    span_min: int = 8
    span_max: int = 16
    # predictor
    predictor_hidden: int = 512
    predictor_depth: int = 2
    # loss — λ=0.1 konstan = sweet spot empiris (run 7/9); schedule besar-awal collapse (run 1-2)
    lambda_start: float = 0.1
    lambda_end: float = 0.1
    lambda_decay_frac: float = 0.0
    sigreg_num_slices: int = 256
    sigreg_int_points: int = 17
    sigreg_target: str = "gaussian"   # "gaussian" for N(0, sigma^2 * I) matching
    # training — default = config run 9 GODFATHER (batch 32, 1500 steps, ~5 min RTX 4080)
    batch_size: int = 32
    seq_len: int = 256
    lr: float = 1e-5                  # small LR — we're post-training pretrained weights
    warmup_steps: int = 200
    max_steps: int = 1500
    eval_every: int = 500
    budget_seconds: int = 1800        # 30-minute hard cap
    grad_clip: float = 1.0
    weight_decay: float = 0.01
    # system
    device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16
    seed: int = 42
    save_path: str = ""               # kalau diisi: torch.save encoder state_dict ke path ini di akhir run


cfg = Config()
DEVICE = cfg.device
torch.manual_seed(cfg.seed)
np.random.seed(cfg.seed)


# ---------- Model: pretrained BERT + small predictor MLP ----------

class Predictor(nn.Module):
    def __init__(self, dim, hidden, depth):
        super().__init__()
        layers = [nn.Linear(dim, hidden), nn.GELU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.GELU()]
        layers += [nn.Linear(hidden, dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def build_models(cfg: Config):
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    encoder = AutoModel.from_pretrained(cfg.base_model)
    encoder.to(DEVICE)
    dim = encoder.config.hidden_size
    predictor = Predictor(dim, cfg.predictor_hidden, cfg.predictor_depth).to(DEVICE)
    mask_token_id = tokenizer.mask_token_id
    pad_token_id = tokenizer.pad_token_id
    return tokenizer, encoder, predictor, dim, mask_token_id, pad_token_id


# ---------- SIGReg (Epps-Pulley characteristic function test vs N(0,1)) ----------

def sigreg_loss(z: torch.Tensor, global_step: int, num_slices: int, int_points: int) -> torch.Tensor:
    """
    z: (N, D) embedding tensor.
    Projects to M random unit directions; compares 1D projection empirical CF vs N(0,1) CF.
    Reference: LeJEPA paper Algorithm 1 (Balestriero & LeCun 2025).

    LeJEPA intent: match N(0, I). Do NOT per-direction normalize — let the loss penalize
    scale mismatch directly (this forces encoder to output unit-variance-per-direction).
    Per-direction normalization makes the statistic scale-invariant and too permissive
    (cone-collapse passes the test).
    """
    N, D = z.shape
    device = z.device
    g = torch.Generator(device=device)
    g.manual_seed(global_step)
    A = torch.randn(D, num_slices, generator=g, device=device, dtype=z.dtype)
    A = A / (A.norm(dim=0, keepdim=True) + 1e-8)
    zp = z @ A  # (N, num_slices). NOT normalized — raw projections.
    # Epps-Pulley weighted L2 in CF space vs phi(t) = exp(-t^2/2)
    t = torch.linspace(-5, 5, int_points, device=device, dtype=z.dtype)
    target_cf = torch.exp(-0.5 * t * t)   # real, symmetric
    tX = zp.unsqueeze(2) * t              # (N, num_slices, T)
    ecf_r = tX.cos().mean(dim=0)          # (num_slices, T)
    ecf_i = tX.sin().mean(dim=0)
    err = (ecf_r - target_cf).pow(2) + ecf_i.pow(2)
    weight = target_cf  # Gaussian window (same as target CF value)
    # NOTE: LeJEPA paper multiplies by N (Epps-Pulley chi-sq scaling). For training loss
    # we want batch-invariant scale, so we skip the * N (treat as per-sample statistic).
    stat_per_slice = torch.trapz(err * weight, t, dim=1)
    return stat_per_slice.mean()


# ---------- Masking ----------

def sample_span_mask(B, T, cfg: Config, device, special_positions=None):
    """
    Multi-block non-overlapping span mask. Returns bool (B, T). True = masked position.
    special_positions: (B, T) bool — positions NOT to mask (e.g., pad, [CLS], [SEP]).
    """
    mask = torch.zeros(B, T, dtype=torch.bool, device=device)
    for b in range(B):
        placed = 0
        tries = 0
        while placed < cfg.num_spans and tries < 30:
            span_len = np.random.randint(cfg.span_min, cfg.span_max + 1)
            start = np.random.randint(1, max(T - span_len - 1, 2))
            end = start + span_len
            if special_positions is not None and special_positions[b, start:end].any():
                tries += 1
                continue
            if mask[b, start:end].any():
                tries += 1
                continue
            mask[b, start:end] = True
            placed += 1
            tries += 1
    return mask


def build_inputs(tokens, mask_token_id, pad_token_id, cfg, mask_spans=True):
    """
    tokens: (B, T) long (already token-ids from prepare.get_batch).
    Returns dict with 'input_ids', 'attention_mask', 'span_mask' (if mask_spans).
    """
    B, T = tokens.shape
    # prepend [CLS] and append [SEP]? For post-training we keep raw ids (wikitext has SEP already).
    # For BERT, we'll use simple attention_mask based on pad.
    attention_mask = (tokens != pad_token_id).long()
    if mask_spans:
        not_special = attention_mask.bool()   # avoid masking pad
        span_mask = sample_span_mask(B, T, cfg, tokens.device, special_positions=~not_special)
        masked_ids = tokens.clone()
        masked_ids[span_mask] = mask_token_id
        return {"input_ids": masked_ids, "attention_mask": attention_mask, "span_mask": span_mask}
    else:
        return {"input_ids": tokens, "attention_mask": attention_mask, "span_mask": None}


# ---------- Loss ----------

def mean_pool(hidden, attention_mask):
    """Mean pool over valid tokens. hidden: (B, T, D), attention_mask: (B, T)."""
    mask = attention_mask.unsqueeze(-1).float()
    summed = (hidden * mask).sum(dim=1)
    count = mask.sum(dim=1).clamp_min(1)
    return summed / count


def compute_loss(tokens, encoder, predictor, tokenizer, global_step: int, cfg: Config):
    """
    Forward: target on full input, online on masked input. Predict masked positions.
    """
    pad = tokenizer.pad_token_id
    mask_id = tokenizer.mask_token_id

    # target: encode FULL input (no span masking). WITH grad enabled so SIGReg can flow.
    # Stop-gradient is applied ONLY on pred loss target (to prevent predictor shortcut).
    # SIGReg gradient on target_hidden still updates encoder → actually enforces isotropy.
    full = build_inputs(tokens, mask_id, pad, cfg, mask_spans=False)
    target_out = encoder(input_ids=full["input_ids"], attention_mask=full["attention_mask"])
    target_hidden = target_out.last_hidden_state  # (B, T, D) -- grad enabled

    # online: encode MASKED input
    online = build_inputs(tokens, mask_id, pad, cfg, mask_spans=True)
    online_out = encoder(input_ids=online["input_ids"], attention_mask=online["attention_mask"])
    online_hidden = online_out.last_hidden_state

    # predictor on online hidden at span-mask positions
    span_mask = online["span_mask"]   # (B, T) bool
    pred_hidden = predictor(online_hidden)       # (B, T, D)
    pred_masked = pred_hidden[span_mask]         # (M, D)
    # DETACH target here (only for pred loss) to prevent shortcut collapse via predictor.
    target_masked = target_hidden[span_mask].detach()  # (M, D)

    loss_pred = F.smooth_l1_loss(pred_masked, target_masked)

    # SIGReg: apply on token-level flattened (N*T, D). Many more points = stronger signal.
    # Gemini warned this may destroy Zipfian hierarchy → tank GLUE. Testing empirically.
    # Mask pad positions before flattening.
    am = full["attention_mask"].bool()
    Z_all = target_hidden[am]   # (total_valid_tokens, D) — variable-sized
    loss_sigreg = sigreg_loss(Z_all, global_step, cfg.sigreg_num_slices, cfg.sigreg_int_points)

    # lambda schedule (large-early-lambda per Gemini Q2)
    decay_steps = int(cfg.lambda_decay_frac * cfg.max_steps)
    if global_step < decay_steps:
        # cosine decay from lambda_start to lambda_end
        prog = global_step / max(decay_steps, 1)
        lam = cfg.lambda_end + 0.5 * (cfg.lambda_start - cfg.lambda_end) * (1 + math.cos(math.pi * prog))
    else:
        lam = cfg.lambda_end

    loss = loss_pred + lam * loss_sigreg
    return loss, {"pred": loss_pred.item(), "sigreg": loss_sigreg.item(), "lambda": lam}


def val_loss_fn_factory(encoder, predictor, tokenizer, cfg):
    def loss_fn(tokens):
        pad = tokenizer.pad_token_id
        mask_id = tokenizer.mask_token_id
        full = build_inputs(tokens, mask_id, pad, cfg, mask_spans=False)
        online = build_inputs(tokens, mask_id, pad, cfg, mask_spans=True)
        with torch.autocast(device_type="cuda", dtype=cfg.dtype):
            th = encoder(input_ids=full["input_ids"], attention_mask=full["attention_mask"]).last_hidden_state
            oh = encoder(input_ids=online["input_ids"], attention_mask=online["attention_mask"]).last_hidden_state
            ph = predictor(oh)
            sm = online["span_mask"]
            return F.smooth_l1_loss(ph[sm], th[sm])
    return loss_fn


def encode_sentences_factory(encoder, tokenizer, cfg):
    """Returns function list[str] -> Tensor (N, D) of pooled embeddings."""
    def encode(sentences):
        encoder.eval()
        batch_size = 32
        outs = []
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i : i + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=cfg.seq_len, return_tensors="pt").to(DEVICE)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=cfg.dtype):
                h = encoder(**enc).last_hidden_state
                pooled = mean_pool(h, enc["attention_mask"])
            outs.append(pooled.float().cpu())
        return torch.cat(outs, dim=0)
    return encode


# ---------- Main ----------

def main():
    print("=" * 60)
    print("SIGReg-post training")
    print(f"cfg: {json.dumps({k: v for k, v in asdict(cfg).items() if not isinstance(v, torch.dtype)}, indent=2)}")
    print("=" * 60)

    # re-seed DI SINI (bukan hanya saat import) supaya `train.cfg.seed = X; train.main()`
    # benar-benar mengganti seed — sebelumnya seed hanya efektif saat import module.
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    tokenizer, encoder, predictor, dim, mask_id, pad = build_models(cfg)
    n_params = sum(p.numel() for p in encoder.parameters()) + sum(p.numel() for p in predictor.parameters())
    print(f"Total params: {n_params / 1e6:.1f}M  (encoder {sum(p.numel() for p in encoder.parameters())/1e6:.1f}M + predictor {sum(p.numel() for p in predictor.parameters())/1e6:.1f}M)")
    print(f"Hidden dim: {dim}")

    # Baseline measurements (before any post-training)
    print("\n--- Baseline (pretrained, no post-training) ---")
    baseline_stats = measure(encoder, tokenizer, cfg, label="baseline")

    params = list(encoder.parameters()) + list(predictor.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95))

    def lr_at(step):
        if step < cfg.warmup_steps:
            return cfg.lr * step / cfg.warmup_steps
        prog = (step - cfg.warmup_steps) / max(cfg.max_steps - cfg.warmup_steps, 1)
        return cfg.lr * 0.5 * (1 + math.cos(math.pi * prog))

    start = time.time()
    encoder.train(); predictor.train()
    step = 0
    last_log = start

    while step < cfg.max_steps:
        if time.time() - start > cfg.budget_seconds:
            print(f"\nHit {cfg.budget_seconds}s budget at step {step}, stopping.")
            break
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step)
        tokens = prepare.get_batch("train", cfg.batch_size, cfg.seq_len, DEVICE)
        with torch.autocast(device_type="cuda", dtype=cfg.dtype):
            loss, parts = compute_loss(tokens, encoder, predictor, tokenizer, step, cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()

        if step % 50 == 0:
            dt = time.time() - last_log
            print(f"step {step:5d} | loss {loss.item():.4f} | pred {parts['pred']:.4f} | sigreg {parts['sigreg']:.4f} | lambda {parts['lambda']:.3f} | {dt:.1f}s")
            last_log = time.time()
        step += 1

    # Final eval
    train_seconds = time.time() - start
    print(f"\n--- Final ({step} steps, {train_seconds:.0f}s) ---")
    final_stats = measure(encoder, tokenizer, cfg, label="final",
                          val_loss_fn=val_loss_fn_factory(encoder, predictor, tokenizer, cfg))

    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9

    # Summary block for autoresearch grep
    print("\n---")
    print(f"val_loss:           {final_stats.get('val_loss', float('nan')):.6f}")
    print(f"training_seconds:   {train_seconds:.1f}")
    print(f"peak_vram_gb:       {peak_vram_gb:.2f}")
    print(f"stsb_baseline:      {baseline_stats['stsb']:.4f}")
    print(f"stsb_final:         {final_stats['stsb']:.4f}")
    print(f"stsb_delta:         {(final_stats['stsb'] - baseline_stats['stsb']):.4f}")
    print(f"r1_baseline:        {baseline_stats['recall_at_1']:.4f}")
    print(f"r1_final:           {final_stats['recall_at_1']:.4f}")
    print(f"r1_delta:           {(final_stats['recall_at_1'] - baseline_stats['recall_at_1']):.4f}")
    print(f"r5_baseline:        {baseline_stats['recall_at_5']:.4f}")
    print(f"r5_final:           {final_stats['recall_at_5']:.4f}")
    print(f"mrr_baseline:       {baseline_stats['mrr']:.4f}")
    print(f"mrr_final:          {final_stats['mrr']:.4f}")
    print(f"mrr_delta:          {(final_stats['mrr'] - baseline_stats['mrr']):.4f}")
    print(f"cos_random_base:    {baseline_stats['anisotropy']['avg_cosine_random']:.4f}")
    print(f"cos_random_final:   {final_stats['anisotropy']['avg_cosine_random']:.4f}")
    print(f"eff_rank_base:      {baseline_stats['anisotropy']['eff_rank_ratio']:.4f}")
    print(f"eff_rank_final:     {final_stats['anisotropy']['eff_rank_ratio']:.4f}")
    print(f"num_steps:          {step}")
    print(f"num_params_M:       {n_params / 1e6:.1f}")

    if cfg.save_path:
        torch.save(encoder.state_dict(), cfg.save_path)
        print(f"saved encoder state_dict -> {cfg.save_path}")


def measure(encoder, tokenizer, cfg, label="", val_loss_fn=None):
    """Measure anisotropy + STS-B + (optional) val loss."""
    encoder.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=cfg.dtype):
        # pooled embeddings on val batches for anisotropy
        all_pooled = []
        for x in prepare.deterministic_val_batches(32, seq_len=cfg.seq_len, n_batches=4):
            x = x.to(DEVICE)
            attention_mask = (x != tokenizer.pad_token_id).long()
            h = encoder(input_ids=x, attention_mask=attention_mask).last_hidden_state
            all_pooled.append(mean_pool(h, attention_mask).float().cpu())
        Z = torch.cat(all_pooled, dim=0)
    aniso = prepare.compute_anisotropy(Z.to(DEVICE))
    print(f"[{label}] anisotropy cos_random={aniso['avg_cosine_random']:.4f}  eff_rank={aniso['eff_rank_ratio']:.4f}  mean_norm={aniso['mean_norm']:.2f}")

    # STS-B (Pearson + retrieval Recall@1/@5/MRR)
    enc_fn = encode_sentences_factory(encoder, tokenizer, cfg)
    stsb = prepare.eval_sts_b(enc_fn, device=DEVICE)
    print(f"[{label}] STS-B Pearson: {stsb['pearson']:.4f}  R@1: {stsb['recall_at_1']:.4f}  R@5: {stsb['recall_at_5']:.4f}  MRR: {stsb['mrr']:.4f}")

    out = {"anisotropy": aniso, "stsb": stsb["pearson"], "recall_at_1": stsb["recall_at_1"], "recall_at_5": stsb["recall_at_5"], "mrr": stsb["mrr"]}
    if val_loss_fn is not None:
        with torch.autocast(device_type="cuda", dtype=cfg.dtype):
            vl = prepare.evaluate_val_loss(val_loss_fn, cfg.batch_size, cfg.seq_len, DEVICE)
        out["val_loss"] = vl
        print(f"[{label}] val_loss: {vl:.6f}")
    encoder.train()
    return out


if __name__ == "__main__":
    main()
