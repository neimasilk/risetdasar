"""
spectral_margin.py — instrumen penentu untuk mekanisme "coarse axes drown fine axes".

Temuan spectral_surgery.py yang harus dijelaskan:
  (a) abtt-16 in-domain = full whitening (R@1 0.8182) — fenomena ~16 arah;
  (b) TAPI rho (reliabilitas pasangan) arah head TINGGI (PC0 0.94) — head bukan noise;
  (c) stats wikitext tidak berguna (abtt-wiki max +1.1pp) — arah harus in-domain;
  (d) SIGReg-wikitext transfer +6pp padahal PCA-wikitext tidak — suppression
      weight-space lebih general daripada basis PCA korpus.

Hipotesis mekanisme: arah head = sumbu topik/genre KASAR. Pasangan gold setuju
di sumbu itu (rho tinggi) tapi hard negative SE-CLUSTER juga setuju → sumbu head
tidak membedakan kandidat confusable, dan karena variansinya dominan ia
menenggelamkan sumbu halus yang diskriminatif.

Instrumen:
  1. Margin spectrum: m_i = E_pairs[q_i p_i] - E_hardneg[q_i n_i] per arah PC
     (hard negative = top-10 kandidat non-match di bawah cosine identity).
     Prediksi: head punya hardneg_i ≈ signal_i (margin kecil relatif variansi);
     mid-spectrum margin relatif besar.
  2. Cluster probe: k-means (k=8) di embedding dev; per arah PC ukur rasio
     variansi between-cluster / total. Prediksi: head dominan between-cluster.
  3. Axis-aligned ablation (Timkey & van Schijndel): buang top-k KOORDINAT
     (bukan PC) berdasarkan variansi, stats dari stsb-train vs wikitext.
     Uji: apakah rogue-axis koordinat lebih universal antar korpus daripada PC.

Output: stdout + spectral_margin.tsv (margin & cluster spectrum per arah).
"""
import json

import numpy as np
import torch
import torch.nn.functional as F

import prepare
import train as T
from posthoc_baseline import pooled_wikitext_embeddings
from spectral_surgery import (STSB_TRAIN_PAIRS, _cache_stsb_train_pairs,
                              eig_stats, eval_stsb_from_embeddings)

DEVICE = "cuda"
N_HARD = 10
OUT_TSV = "spectral_margin.tsv"


def hard_negative_margin_spectrum(mu, U, evals, E1, E2, gold):
    """Per arah PC: signal (gold pair), hardneg (top-10 non-match), margin."""
    e1 = F.normalize(E1.float(), p=2, dim=-1).numpy()
    e2 = F.normalize(E2.float(), p=2, dim=-1).numpy()
    pos_idx = np.where(gold >= 4)[0]
    sim_mat = e1[pos_idx] @ e2.T
    A = (E1.float() - mu) @ U   # PC basis
    B = (E2.float() - mu) @ U
    sig, hng = [], []
    for i, q in enumerate(pos_idx):
        order = np.argsort(-sim_mat[i])
        negs = [j for j in order if j != q][:N_HARD]
        sig.append(A[q] * B[q])
        hng.append((A[q].unsqueeze(0) * B[torch.tensor(negs)]).mean(dim=0))
    sig = torch.stack(sig).mean(dim=0)
    hng = torch.stack(hng).mean(dim=0)
    return sig / evals, hng / evals   # dinormalisasi variansi arah


def cluster_between_ratio(mu, U, Z, k=8, iters=50, seed=42):
    """k-means sederhana di ruang asli; rasio var between-cluster per arah PC."""
    torch.manual_seed(seed)
    Zf = Z.float()
    cent = Zf[torch.randperm(Zf.shape[0])[:k]].clone()
    for _ in range(iters):
        d = torch.cdist(Zf, cent)
        assign = d.argmin(dim=1)
        for c in range(k):
            m = assign == c
            if m.any():
                cent[c] = Zf[m].mean(dim=0)
    P = (Zf - mu) @ U
    overall = P.var(dim=0, unbiased=False).clamp_min(1e-9)
    between = torch.zeros_like(overall)
    for c in range(k):
        m = assign == c
        if m.any():
            w = m.float().mean()
            between += w * (P[m].mean(dim=0) - P.mean(dim=0)).pow(2)
    return between / overall, assign


def axis_ablation(Z_stats, E1, E2, gold, label, rows):
    """Buang top-k KOORDINAT berdasar variansi (axis-aligned, bukan PC)."""
    var = Z_stats.float().var(dim=0)
    order = torch.argsort(var, descending=True)
    for k in [1, 2, 4, 8, 16, 32, 64]:
        w = torch.ones(Z_stats.shape[1])
        w[order[:k]] = 0.0
        f = lambda X: X.float() * w
        m = eval_stsb_from_embeddings(f(E1), f(E2), gold)
        rows.append((f"axis-drop-{k}", label, m))
        print(f"[axis-drop-{k:3d}/{label:10s}] pearson={m['pearson']:.4f}  "
              f"R@1={m['recall_at_1']:.4f}  MRR={m['mrr']:.4f}")
    return [int(i) for i in order[:16]]


def main():
    _cache_stsb_train_pairs()
    with open(prepare.CACHE_DIR / "stsb_dev.json", "r", encoding="utf-8") as f:
        dev = json.load(f)
    with open(STSB_TRAIN_PAIRS, "r", encoding="utf-8") as f:
        trainp = json.load(f)
    dev_s1 = [d["s1"] for d in dev]; dev_s2 = [d["s2"] for d in dev]
    gold = np.array([d["label"] for d in dev])

    cfg = T.cfg
    tokenizer, encoder, _, _, _, _ = T.build_models(cfg)
    encoder.eval()
    enc = T.encode_sentences_factory(encoder, tokenizer, cfg)
    E1 = enc(dev_s1); E2 = enc(dev_s2)
    all_train_sents = sorted({d["s1"] for d in trainp} | {d["s2"] for d in trainp})
    Z_train = enc(all_train_sents)
    Z_wiki = pooled_wikitext_embeddings(encoder, tokenizer, cfg, 4096)
    del encoder
    torch.cuda.empty_cache()

    mu, evals, U = eig_stats(Z_train)

    # --- 1. margin spectrum ---
    sig, hng = hard_negative_margin_spectrum(mu, U, evals, E1, E2, gold)
    print("\n--- margin spectrum (per arah PC, dinormalisasi variansi) ---")
    print("idx\tsignal/var\thardneg/var\tmargin/var")
    for i in list(range(16)) + [31, 63, 127, 255, 511]:
        print(f"{i}\t{sig[i]:.4f}\t{hng[i]:.4f}\t{sig[i]-hng[i]:.4f}")

    # --- 2. cluster probe ---
    Z_dev = torch.cat([E1, E2], dim=0)
    ratio, assign = cluster_between_ratio(mu, U, Z_dev, k=8)
    sizes = torch.bincount(assign).tolist()
    print(f"\n--- cluster probe (k-means k=8 di dev, sizes={sizes}) ---")
    print("idx\tbetween_var_ratio")
    for i in list(range(16)) + [31, 63, 127, 255, 511]:
        print(f"{i}\t{ratio[i]:.4f}")
    head_mean = ratio[:16].mean(); mid_mean = ratio[16:256].mean()
    print(f"mean between-ratio: head(0-15)={head_mean:.4f}  mid(16-255)={mid_mean:.4f}")

    # --- 3. axis-aligned ablation ---
    print("\n--- axis-aligned ablation (koordinat, bukan PC) ---")
    rows = []
    top_t = axis_ablation(Z_train, E1, E2, gold, "stsb-train", rows)
    top_w = axis_ablation(Z_wiki, E1, E2, gold, "wikitext", rows)
    overlap = len(set(top_t) & set(top_w))
    print(f"top-16 koordinat variansi: overlap stsb-train vs wikitext = {overlap}/16")
    print(f"  stsb-train: {top_t}\n  wikitext  : {top_w}")

    with open(OUT_TSV, "w", encoding="utf-8") as f:
        f.write("idx\tsignal_over_var\thardneg_over_var\tbetween_cluster_ratio\n")
        for i in range(evals.shape[0]):
            f.write(f"{i}\t{sig[i]:.6f}\t{hng[i]:.6f}\t{ratio[i]:.6f}\n")
        f.write(f"# axis_overlap_top16 {overlap}/16; stsb={top_t}; wiki={top_w}\n")
        for name, label, m in rows:
            f.write(f"# {name}/{label}: r1={m['recall_at_1']:.4f} pearson={m['pearson']:.4f} mrr={m['mrr']:.4f}\n")
    print(f"\nWrote {OUT_TSV}")


if __name__ == "__main__":
    main()
