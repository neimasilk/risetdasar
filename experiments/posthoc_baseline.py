"""
posthoc_baseline.py — post-hoc centering/whitening baselines on FROZEN pretrained BERT.

Tujuan (review 2026-06-10): menguji apakah gain retrieval SIGReg post-training
(run 9: R@1 +7.2pp) bisa direplikasi transform post-hoc murah TANPA training.
Motivasi: di run 9 mean_norm menyusut 7.86->3.14 dan eff_rank turun — indikasi
penurunan cos_random mungkin sebagian efek mean-shrinking, yang bisa ditiru
gratis oleh mean-centering (BERT-flow / Su et al 2021 whitening).

Transforms:
  - identity : sanity check, harus match r1_baseline 0.7159 dari run 9
  - center   : z - mu
  - whiten   : (z - mu) @ U diag(1/sqrt(s))  (full whitening, Su et al 2021)

Sumber statistik (mu, cov):
  - wikitext : 4096 pooled embeddings dari train split (domain-transfer, fair
               vs SIGReg yang juga hanya melihat wikitext)
  - stsb     : kalimat eval STS-B sendiri (transductive, upper bound post-hoc)

Tidak mengubah prepare.py / train.py. Frozen encoder — tidak ada training.
"""
import json

import numpy as np
import torch
import torch.nn.functional as F

import prepare
import train as T

DEVICE = "cuda"
N_WIKI_STATS = 4096
SEED = 42


def pooled_wikitext_embeddings(encoder, tokenizer, cfg, n_total, batch_size=32):
    """Pooled embeddings of random wikitext TRAIN sequences (seeded)."""
    np.random.seed(SEED)
    outs = []
    encoder.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=cfg.dtype):
        for _ in range(n_total // batch_size):
            x = prepare.get_batch("train", batch_size, cfg.seq_len, DEVICE)
            am = (x != tokenizer.pad_token_id).long()
            h = encoder(input_ids=x, attention_mask=am).last_hidden_state
            outs.append(T.mean_pool(h, am).float().cpu())
    return torch.cat(outs, dim=0)


def fit_transform(Z, kind):
    """Returns f(numpy/tensor (N,D)) -> transformed tensor, fitted on Z (N,D) float32."""
    Z = Z.float()
    mu = Z.mean(dim=0, keepdim=True)
    if kind == "identity":
        return lambda X: X
    if kind == "center":
        return lambda X: X - mu.to(X.device)
    if kind == "whiten":
        Zc = Z - mu
        cov = Zc.t() @ Zc / max(Z.shape[0] - 1, 1)
        # eigendecomposition; clamp for numerical stability (N may be < ~5*D)
        s, U = torch.linalg.eigh(cov)
        s = s.clamp_min(1e-6)
        W = U @ torch.diag(s.rsqrt())
        return lambda X: (X - mu.to(X.device)) @ W.to(X.device)
    raise ValueError(kind)


def main():
    cfg = T.cfg
    tokenizer, encoder, _, _, _, _ = T.build_models(cfg)
    encoder.eval()
    base_encode = T.encode_sentences_factory(encoder, tokenizer, cfg)

    # --- statistic sources ---
    print("Computing wikitext stats embeddings ...")
    Z_wiki = pooled_wikitext_embeddings(encoder, tokenizer, cfg, N_WIKI_STATS)
    print(f"  Z_wiki: {tuple(Z_wiki.shape)}")

    print("Computing STS-B stats embeddings ...")
    with open(prepare.CACHE_DIR / "stsb_dev.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    all_sents = [d["s1"] for d in data] + [d["s2"] for d in data]
    Z_stsb = base_encode(all_sents)
    print(f"  Z_stsb: {tuple(Z_stsb.shape)}")

    # --- anisotropy eval embeddings: same deterministic val batches as train.measure ---
    all_pooled = []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=cfg.dtype):
        for x in prepare.deterministic_val_batches(32, seq_len=cfg.seq_len, n_batches=4):
            x = x.to(DEVICE)
            am = (x != tokenizer.pad_token_id).long()
            h = encoder(input_ids=x, attention_mask=am).last_hidden_state
            all_pooled.append(T.mean_pool(h, am).float().cpu())
    Z_val = torch.cat(all_pooled, dim=0)

    results = []
    for stats_name, Z_stats in [("wikitext", Z_wiki), ("stsb", Z_stsb)]:
        for kind in ["identity", "center", "whiten"]:
            if kind == "identity" and stats_name == "stsb":
                continue  # identity independent of stats source
            f = fit_transform(Z_stats, kind)
            enc_fn = lambda sents: f(base_encode(sents))
            aniso = prepare.compute_anisotropy(f(Z_val).to(DEVICE))
            stsb = prepare.eval_sts_b(enc_fn, device=DEVICE)
            row = {
                "transform": kind, "stats": stats_name,
                "pearson": stsb["pearson"], "r1": stsb["recall_at_1"],
                "r5": stsb["recall_at_5"], "mrr": stsb["mrr"],
                "cos_random": aniso["avg_cosine_random"],
                "eff_rank": aniso["eff_rank_ratio"],
            }
            results.append(row)
            print(f"[{stats_name:8s}/{kind:8s}] pearson={row['pearson']:.4f}  "
                  f"R@1={row['r1']:.4f}  R@5={row['r5']:.4f}  MRR={row['mrr']:.4f}  "
                  f"cos_random={row['cos_random']:.4f}  eff_rank={row['eff_rank']:.4f}")

    print("\n--- summary (tsv) ---")
    print("transform\tstats\tpearson\tr1\tr5\tmrr\tcos_random\teff_rank")
    for r in results:
        print(f"{r['transform']}\t{r['stats']}\t{r['pearson']:.4f}\t{r['r1']:.4f}\t"
              f"{r['r5']:.4f}\t{r['mrr']:.4f}\t{r['cos_random']:.4f}\t{r['eff_rank']:.4f}")

    # plain ASCII — stdout Windows default cp1252 tidak bisa encode lambda
    print("\nReferensi run 9 (SIGReg lambda=0.1, 1500 steps): "
          "R@1 0.7879, R@5 0.9280, MRR 0.8527, pearson 0.5821, cos_random 0.3940")


if __name__ == "__main__":
    main()
