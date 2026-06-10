"""
sigreg_indomain.py — fair in-domain comparison (open-question 2b, 2026-06-10).

Pertanyaan: whitening transductive (fit di kalimat eval) memberi R@1 +9.9pp >
SIGReg fit-wikitext +7.2pp. Apakah SIGReg menang kalau diberi akses korpus
yang SAMA dengan whitening?

Protokol fair (inductive): kedua metode hanya melihat kalimat STS-B TRAIN split
(unlabeled, ~11K kalimat unik) — bukan kalimat dev yang dipakai eval.
  - whiten-stsb-train : post-hoc whitening, statistik dari kalimat train.
  - sigreg-stsb-train : SIGReg post-training (config run 9) pada kalimat train
                        yang di-pack jadi stream 256-token ala prepare.py.
Referensi dari run sebelumnya: base R@1 0.7159; SIGReg-wikitext 0.7879;
whiten-transductive(dev) 0.8144.

Catatan teknis: HF load_dataset crash kalau encoder sudah di GPU (HANDOFF §3)
— maka kalimat train di-cache ke JSON SEBELUM build model.
"""
import json
import math
import time

import numpy as np
import torch

import prepare
import train as T
from posthoc_baseline import fit_transform

DEVICE = "cuda"
SEED = 42

STSB_TRAIN_CACHE = prepare.CACHE_DIR / "stsb_train_sentences.json"


def _cache_stsb_train():
    if STSB_TRAIN_CACHE.exists():
        return
    print("Caching STS-B train sentences ...")
    from datasets import load_dataset
    ds = load_dataset("glue", "stsb", split="train")
    sents = sorted({ex["sentence1"] for ex in ds} | {ex["sentence2"] for ex in ds})
    with open(STSB_TRAIN_CACHE, "w", encoding="utf-8") as f:
        json.dump(sents, f)
    print(f"Wrote {len(sents)} unique sentences to {STSB_TRAIN_CACHE}")


def pack_tokens(sents, tokenizer):
    """Pack kalimat jadi satu stream token + [SEP], ala prepare._tokenize_and_shard."""
    ids = []
    for s in sents:
        ids.extend(tokenizer.encode(s, add_special_tokens=False))
        ids.append(tokenizer.sep_token_id)
    return np.array(ids, dtype=np.int64)


def train_sigreg_on(arr, cfg):
    """Training loop identik train.main() tapi batch dari `arr` (packed in-domain)."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    tokenizer, encoder, predictor, _, _, _ = T.build_models(cfg)

    def get_batch(bs, seq_len):
        idx = np.random.randint(0, len(arr) - seq_len - 1, size=(bs,))
        x = np.stack([arr[i : i + seq_len] for i in idx])
        return torch.from_numpy(x).to(DEVICE, non_blocking=True)

    params = list(encoder.parameters()) + list(predictor.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95))

    def lr_at(step):
        if step < cfg.warmup_steps:
            return cfg.lr * step / cfg.warmup_steps
        prog = (step - cfg.warmup_steps) / max(cfg.max_steps - cfg.warmup_steps, 1)
        return cfg.lr * 0.5 * (1 + math.cos(math.pi * prog))

    encoder.train(); predictor.train()
    start = time.time()
    for step in range(cfg.max_steps):
        if time.time() - start > cfg.budget_seconds:
            print(f"budget hit at step {step}"); break
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step)
        tokens = get_batch(cfg.batch_size, cfg.seq_len)
        with torch.autocast(device_type="cuda", dtype=cfg.dtype):
            loss, parts = T.compute_loss(tokens, encoder, predictor, tokenizer, step, cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        if step % 100 == 0:
            print(f"step {step:5d} | loss {loss.item():.4f} | pred {parts['pred']:.4f} | sigreg {parts['sigreg']:.4f}")
    return tokenizer, encoder


def report(label, stsb, aniso=None):
    extra = f"  cos_random={aniso['avg_cosine_random']:.4f}  eff_rank={aniso['eff_rank_ratio']:.4f}" if aniso else ""
    print(f"[{label}] pearson={stsb['pearson']:.4f}  R@1={stsb['recall_at_1']:.4f}  "
          f"R@5={stsb['recall_at_5']:.4f}  MRR={stsb['mrr']:.4f}{extra}")


def main():
    _cache_stsb_train()  # SEBELUM model ke GPU
    with open(STSB_TRAIN_CACHE, "r", encoding="utf-8") as f:
        sents = json.load(f)
    print(f"{len(sents)} unique STS-B train sentences")

    cfg = T.cfg  # default = config run 9 GODFATHER

    # --- Baseline frozen encoder + whitening fit stsb-train (post-hoc, fair) ---
    tokenizer, encoder, _, _, _, _ = T.build_models(cfg)
    encoder.eval()
    base_encode = T.encode_sentences_factory(encoder, tokenizer, cfg)
    Z_train = base_encode(sents)
    for kind in ["center", "whiten"]:
        f = fit_transform(Z_train, kind)
        stsb = prepare.eval_sts_b(lambda s: f(base_encode(s)), device=DEVICE)
        report(f"{kind}-stsb-train (post-hoc)", stsb)

    del encoder
    torch.cuda.empty_cache()

    # --- SIGReg post-training pada korpus yang sama (in-domain, fair) ---
    arr = pack_tokens(sents, tokenizer)
    print(f"packed stream: {len(arr):,} tokens (~{len(arr)//(cfg.batch_size*cfg.seq_len)} steps/epoch)")
    tokenizer, encoder2 = train_sigreg_on(arr, cfg)
    stats = T.measure(encoder2, tokenizer, cfg, label="sigreg-stsb-train")

    print("\n--- summary ---")
    print("Referensi: base R@1 0.7159 | SIGReg-wikitext 0.7879 | whiten-transductive(dev) 0.8144")
    print(f"sigreg-stsb-train R@1: {stats['recall_at_1']:.4f}  MRR: {stats['mrr']:.4f}  pearson: {stats['stsb']:.4f}")


if __name__ == "__main__":
    main()
